//! fleetr-sim chaos test for the real filter/score/CAS-bind path
//! (fleetr-project/fleetr-sched#12).
//!
//! Two scheduler actors poll a fake API store actor for a snapshot, run this
//! crate's real [`fleetr_sched::schedule`] on it, and send every resulting
//! [`Bind`] back to the store. The store applies a bind only as the atomic
//! Pod+Node compare-and-swap the crate docs require: the Pod must still be
//! unbound at `pod_resource_version` and the Node still at
//! `node_resource_version`; a successful bind rewrites both objects and
//! bumps both resourceVersions to a fresh store revision. A conflict is
//! dropped, exactly as a real caller must re-snapshot and re-schedule
//! rather than retry the same `Bind`.
//!
//! Invariant, checked after every simulator step: no Pod uid is ever bound
//! to two Nodes, a bound Pod stays bound to the same Node, and no Node's
//! bound Pods request more than its capacity. After the chaos phase the
//! faults stop, the partition heals, crashed actors restart, and every
//! (schedulable) Pod must end up bound exactly once.
//!
//! The test can fail: with the store's CAS check removed (a bind that
//! blindly overwrites `node_name`), the second scheduler's stale decision
//! rebinds Pods to a different Node and the per-step checker trips. That
//! mutant was verified locally and is not committed; flip `cas` to `false`
//! in `cluster` to reproduce it.

use fleetr_api::types::{Container, Node, NodeSpec, ObjectMeta, Pod, Resources};
use fleetr_sched::{schedule, Bind};
use fleetr_sim::{Faults, Input, Node as SimNode, NodeId, Sim, Stats, Time};
use std::collections::BTreeMap;

const STORE: NodeId = 0;
const PODS: usize = 12;
const NODES: usize = 3;

#[derive(Clone, Debug)]
enum Msg {
    /// Scheduler -> store: send me a snapshot.
    SnapshotRequest,
    /// Store -> scheduler: the objects as of now (possibly stale by the
    /// time the scheduler acts on them; that is the point).
    Snapshot { nodes: Vec<Node>, pods: Vec<Pod> },
    /// Scheduler -> store: one decision from `schedule`.
    Bind(Bind),
}

/// Fake API store: the only durable actor. `cas` is the atomic Pod+Node
/// compare-and-swap; it is always `true` in the committed test.
#[derive(Clone)]
struct Store {
    nodes: Vec<Node>,
    pods: Vec<Pod>,
    revision: u64,
    cas: bool,
    bind_attempts: u64,
    bind_conflicts: u64,
    bind_successes: u64,
}

impl Store {
    fn bind(&mut self, bind: &Bind) {
        self.bind_attempts += 1;
        let Some(pod) = self.pods.iter().position(|p| p.metadata.name == bind.pod) else {
            self.bind_conflicts += 1;
            return;
        };
        let Some(node) = self.nodes.iter().position(|n| n.metadata.name == bind.node) else {
            self.bind_conflicts += 1;
            return;
        };
        if self.cas
            && (self.pods[pod].spec.node_name.is_some()
                || self.pods[pod].metadata.resource_version != bind.pod_resource_version
                || self.nodes[node].metadata.resource_version != bind.node_resource_version)
        {
            self.bind_conflicts += 1;
            return;
        }
        self.revision += 1;
        let revision = self.revision;
        self.pods[pod].spec.node_name = Some(bind.node.clone());
        self.pods[pod].metadata.resource_version = revision;
        self.nodes[node].metadata.resource_version = revision;
        self.bind_successes += 1;
    }
}

/// One scheduler replica. Stateless apart from its poll phase: a crash loses
/// nothing, matching the real scheduler, which re-snapshots after restart.
struct Scheduler {
    /// Polls the store every 3 ticks, offset so the two replicas contend
    /// from snapshots taken at different times.
    offset: u64,
}

enum Actor {
    Store(Store),
    Scheduler(Scheduler),
}

struct Member {
    actor: Actor,
}

impl SimNode for Member {
    type Msg = Msg;
    type Cmd = ();

    fn handle(&mut self, now: Time, input: Input<Msg, ()>) -> Vec<(NodeId, Msg)> {
        match (&mut self.actor, input) {
            (Actor::Store(store), Input::Message { from, msg }) => match msg {
                Msg::SnapshotRequest => vec![(
                    from,
                    Msg::Snapshot {
                        nodes: store.nodes.clone(),
                        pods: store.pods.clone(),
                    },
                )],
                Msg::Bind(bind) => {
                    store.bind(&bind);
                    Vec::new()
                }
                Msg::Snapshot { .. } => Vec::new(),
            },
            (Actor::Scheduler(scheduler), Input::Tick) => {
                if now % 3 == scheduler.offset {
                    vec![(STORE, Msg::SnapshotRequest)]
                } else {
                    Vec::new()
                }
            }
            (Actor::Scheduler(_), Input::Message { msg, .. }) => match msg {
                Msg::Snapshot { nodes, pods } => schedule(&nodes, &pods)
                    .into_iter()
                    .map(|bind| (STORE, Msg::Bind(bind)))
                    .collect(),
                Msg::SnapshotRequest | Msg::Bind(_) => Vec::new(),
            },
            _ => Vec::new(),
        }
    }

    fn recover(&self) -> Self {
        // The store's objects are durable; a scheduler persists nothing.
        match &self.actor {
            Actor::Store(store) => Member {
                actor: Actor::Store(store.clone()),
            },
            Actor::Scheduler(scheduler) => Member {
                actor: Actor::Scheduler(Scheduler {
                    offset: scheduler.offset,
                }),
            },
        }
    }

    fn role(&self) -> &'static str {
        match self.actor {
            Actor::Store(_) => "store",
            Actor::Scheduler(_) => "scheduler",
        }
    }
}

fn node(name: &str, resource_version: u64) -> Node {
    let mut node = Node {
        metadata: ObjectMeta {
            name: name.into(),
            resource_version,
            uid: format!("uid-{name}"),
            ..Default::default()
        },
        spec: NodeSpec {
            capacity: Resources {
                cpu_millis: 2000,
                memory_bytes: 2000,
            },
            ..Default::default()
        },
        ..Default::default()
    };
    node.status.ready = true;
    node
}

fn pod(index: usize) -> Pod {
    // Varied requests so filter/score decisions differ per Pod; total
    // demand fits total capacity, so every Pod is schedulable.
    let request = 100 + (index as u64 % 3) * 100;
    let mut pod = Pod::default();
    pod.metadata.name = format!("p{index}");
    pod.metadata.uid = format!("uid-p{index}");
    pod.metadata.resource_version = 10 + index as u64;
    pod.spec.containers = vec![Container {
        name: "c".into(),
        resources: Resources {
            cpu_millis: request,
            memory_bytes: request,
        },
        ..Default::default()
    }];
    pod
}

fn cluster() -> Vec<Member> {
    let store = Store {
        nodes: (0..NODES)
            .map(|i| node(&format!("n{i}"), 1 + i as u64))
            .collect(),
        pods: (0..PODS).map(pod).collect(),
        revision: 100,
        cas: true,
        bind_attempts: 0,
        bind_conflicts: 0,
        bind_successes: 0,
    };
    vec![
        Member {
            actor: Actor::Store(store),
        },
        Member {
            actor: Actor::Scheduler(Scheduler { offset: 0 }),
        },
        Member {
            actor: Actor::Scheduler(Scheduler { offset: 1 }),
        },
    ]
}

fn store(sim: &Sim<Member>) -> &Store {
    match &sim.node(STORE).actor {
        Actor::Store(store) => store,
        Actor::Scheduler(_) => unreachable!("member 0 is the store"),
    }
}

/// Per-step invariant checker. `bound` remembers the first Node each Pod uid
/// was seen bound to, so a later rebind to a different Node (the double-bind
/// the CAS exists to prevent) is caught even though the store itself only
/// ever shows one `node_name`.
#[derive(Default)]
struct Checker {
    bound: BTreeMap<String, String>,
}

impl Checker {
    fn check(&mut self, sim: &Sim<Member>) -> Result<(), String> {
        let store = store(sim);
        let mut used: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
        for pod in &store.pods {
            let Some(node_name) = &pod.spec.node_name else {
                continue;
            };
            if !store.nodes.iter().any(|n| &n.metadata.name == node_name) {
                return Err(format!(
                    "pod {} bound to unknown node {node_name}",
                    pod.metadata.name
                ));
            }
            match self.bound.get(&pod.metadata.uid) {
                Some(first) if first != node_name => {
                    return Err(format!(
                        "pod {} (uid {}) bound twice: first to {first}, then to {node_name}",
                        pod.metadata.name, pod.metadata.uid
                    ));
                }
                _ => {
                    self.bound
                        .insert(pod.metadata.uid.clone(), node_name.clone());
                }
            }
            let entry = used.entry(node_name.as_str()).or_default();
            for container in &pod.spec.containers {
                entry.0 += container.resources.cpu_millis;
                entry.1 += container.resources.memory_bytes;
            }
        }
        for node in &store.nodes {
            let (cpu, memory) = used
                .get(node.metadata.name.as_str())
                .copied()
                .unwrap_or_default();
            let capacity = node.spec.capacity;
            if cpu > capacity.cpu_millis || memory > capacity.memory_bytes {
                return Err(format!(
                    "node {} overcommitted: {cpu}m/{memory}B bound, capacity {}m/{}B",
                    node.metadata.name, capacity.cpu_millis, capacity.memory_bytes
                ));
            }
        }
        Ok(())
    }
}

#[test]
fn two_schedulers_never_bind_a_pod_twice_under_chaos() {
    let mut total = Stats::default();
    let mut conflicts = 0u64;
    for seed in 0..150 {
        let mut sim = Sim::new(cluster(), seed, Faults::CHAOS);
        assert_eq!(sim.ids_with_role("scheduler").len(), 2, "seed {seed}");
        let mut checker = Checker::default();
        sim.run_checked(300, |sim| checker.check(sim))
            .unwrap_or_else(|violation| panic!("chaos phase: {violation}"));
        let stats = sim.stats();
        total.delivered += stats.delivered;
        total.dropped += stats.dropped;
        total.duplicated += stats.duplicated;
        total.reordered += stats.reordered;
        total.partitions += stats.partitions;
        total.crashes += stats.crashes;
        total.restarts += stats.restarts;

        // Heal: no faults, no partition, everyone restarted. The schedulers
        // keep polling, so every schedulable Pod must converge to bound.
        sim.faults = Faults::NONE;
        sim.heal();
        for id in 0..3 {
            sim.restart(id);
        }
        sim.run_checked(200, |sim| checker.check(sim))
            .unwrap_or_else(|violation| panic!("heal phase: {violation}"));

        let store = store(&sim);
        conflicts += store.bind_conflicts;
        assert!(store.bind_attempts >= store.bind_successes, "seed {seed}");
        assert_eq!(
            store.bind_successes, PODS as u64,
            "seed {seed}: each Pod bound exactly once"
        );
        assert_eq!(checker.bound.len(), PODS, "seed {seed}");
        for pod in &store.pods {
            assert!(
                pod.spec.node_name.is_some(),
                "seed {seed}: pod {} never bound after healing",
                pod.metadata.name
            );
        }
    }
    // The sweep is not vacuous: faults really happened, and the two
    // schedulers really contended (stale binds were rejected by the CAS).
    assert!(total.dropped > 0, "no message was ever dropped: {total:?}");
    assert!(
        total.duplicated > 0,
        "no message was ever duplicated: {total:?}"
    );
    assert!(total.reordered > 0, "no message ever reordered: {total:?}");
    assert!(
        total.partitions > 0,
        "no partition ever happened: {total:?}"
    );
    assert!(total.crashes > 0, "no actor ever crashed: {total:?}");
    assert!(total.restarts > 0, "no actor ever restarted: {total:?}");
    assert!(
        conflicts > 0,
        "no bind ever conflicted, so the CAS was never exercised"
    );
}
