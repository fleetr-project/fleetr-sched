//! Scheduler: filter -> score -> bind.
//!
//! Pure function from a snapshot of Nodes and Pods to bind decisions. The
//! caller must write each [`Bind`] through fleetr-api's atomic bind operation
//! (fleetr-project/fleetr-api#25, over HTTP in fleetr-project/fleetr-api#47),
//! which compare-and-swaps both objects in one transaction: the Pod at
//! `pod_resource_version` and the Node at `node_resource_version`. The bind
//! rewrites the Node (bumping its resourceVersion), so a second bind to the
//! same Node in the same batch must expect the Node revision the previous
//! bind returned, not the snapshot's.
//!
//! That atomic Pod+Node CAS is what bounds overcommit across concurrent
//! scheduler runs: two runs from snapshots that each miss the other's bind
//! cannot both land on the same Node version, because the first bind moves
//! the Node's resourceVersion. A conflict on either object means the snapshot
//! is stale; the caller must re-snapshot and re-schedule rather than retry
//! the same [`Bind`].

use fleetr_api::types::{Node, Pod, PodPhase};
use std::collections::BTreeMap;

/// Assign `pod` to `node`.
///
/// The caller must write this through the atomic bind operation, CAS-ing the
/// Pod at `pod_resource_version` and the Node at `node_resource_version`
/// together (see the crate docs). A conflict on either means re-snapshot and
/// re-schedule; for a further bind to the same Node, expect the Node revision
/// the previous bind returned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bind {
    pub pod: String,
    pub pod_resource_version: u64,
    pub node: String,
    pub node_resource_version: u64,
}

/// (cpu_millis, memory_bytes); u128 so sums of u64 requests cannot overflow.
type Amount = (u128, u128);

fn request(pod: &Pod) -> Amount {
    pod.spec.containers.iter().fold((0, 0), |(c, m), k| {
        (
            c + k.resources.cpu_millis as u128,
            m + k.resources.memory_bytes as u128,
        )
    })
}

/// True when every node selector pair equals the Node's label of the same key.
fn selects(pod: &Pod, node: &Node) -> bool {
    pod.spec
        .node_selector
        .iter()
        .all(|(k, v)| node.metadata.labels.get(k) == Some(v))
}

fn consumes(pod: &Pod) -> bool {
    !matches!(pod.status.phase, PodPhase::Succeeded | PodPhase::Failed)
}

/// Least-allocated score: free share after placement, per mille, summed over cpu and memory.
fn score(cap: Amount, used: Amount) -> u128 {
    let free = |c: u128, u: u128| ((c - u) * 1000).checked_div(c).unwrap_or(0);
    free(cap.0, used.0) + free(cap.1, used.1)
}

/// Decide a Node for every unscheduled, non-terminal Pod, in Pod name order.
///
/// Filter: Node is Ready, not unschedulable, its labels contain every key/value
/// of the Pod's node selector (an empty selector matches every Node), and the
/// Pod's requests fit in capacity minus what non-terminal Pods already bound to it request.
/// Score: least-allocated; ties go to the Node with the fewest consuming Pods
/// (already bound plus decided earlier in this call), then to the
/// lexicographically smallest Node name.
/// Pods that fit nowhere get no decision. Decisions in one call account for
/// each other, so a batch never overcommits a Node.
pub fn schedule(nodes: &[Node], pods: &[Pod]) -> Vec<Bind> {
    let mut used: BTreeMap<&str, Amount> = BTreeMap::new();
    let mut count: BTreeMap<&str, usize> = BTreeMap::new();
    for p in pods.iter().filter(|p| consumes(p)) {
        if let Some(n) = &p.spec.node_name {
            *count.entry(n.as_str()).or_default() += 1;
            let r = request(p);
            let u = used.entry(n.as_str()).or_default();
            *u = (u.0 + r.0, u.1 + r.1);
        }
    }
    let mut pending: Vec<&Pod> = pods
        .iter()
        .filter(|p| p.spec.node_name.is_none() && consumes(p))
        .collect();
    pending.sort_by(|a, b| a.metadata.name.cmp(&b.metadata.name));

    let mut binds = Vec::new();
    for pod in pending {
        let req = request(pod);
        let best = nodes
            .iter()
            .filter(|n| n.status.ready && !n.spec.unschedulable && selects(pod, n))
            .filter_map(|n| {
                let u = used
                    .get(n.metadata.name.as_str())
                    .copied()
                    .unwrap_or_default();
                let after = (u.0 + req.0, u.1 + req.1);
                let cap = &n.spec.capacity;
                let cap = (cap.cpu_millis as u128, cap.memory_bytes as u128);
                let c = count.get(n.metadata.name.as_str()).copied().unwrap_or(0);
                (after.0 <= cap.0 && after.1 <= cap.1).then(|| (score(cap, after), c, n, after))
            })
            // Highest score, then fewest consuming Pods, then smallest name.
            .max_by(|a, b| {
                a.0.cmp(&b.0)
                    .then(b.1.cmp(&a.1))
                    .then(b.2.metadata.name.cmp(&a.2.metadata.name))
            });
        if let Some((_, _, node, after)) = best {
            used.insert(node.metadata.name.as_str(), after);
            *count.entry(node.metadata.name.as_str()).or_default() += 1;
            binds.push(Bind {
                pod: pod.metadata.name.clone(),
                pod_resource_version: pod.metadata.resource_version,
                node: node.metadata.name.clone(),
                node_resource_version: node.metadata.resource_version,
            });
        }
    }
    binds
}

#[cfg(test)]
mod tests {
    use super::*;
    use fleetr_api::types::{Container, NodeSpec, ObjectMeta, Resources};

    fn node(name: &str, cpu: u64, mem: u64, rv: u64) -> Node {
        let mut n = Node {
            metadata: ObjectMeta {
                name: name.into(),
                resource_version: rv,
                ..Default::default()
            },
            spec: NodeSpec {
                capacity: Resources {
                    cpu_millis: cpu,
                    memory_bytes: mem,
                },
                ..Default::default()
            },
            ..Default::default()
        };
        n.status.ready = true;
        n
    }

    fn pod(name: &str, cpu: u64, mem: u64, on: Option<&str>) -> Pod {
        let mut p = Pod::default();
        p.metadata.name = name.into();
        p.metadata.resource_version = 7;
        p.spec.containers = vec![Container {
            name: "c".into(),
            resources: Resources {
                cpu_millis: cpu,
                memory_bytes: mem,
            },
            ..Default::default()
        }];
        p.spec.node_name = on.map(Into::into);
        p
    }

    fn placed(binds: &[Bind]) -> Vec<(&str, &str)> {
        binds
            .iter()
            .map(|b| (b.pod.as_str(), b.node.as_str()))
            .collect()
    }

    #[test]
    fn zero_request_pods_spread_evenly() {
        let nodes = vec![
            node("a", 1000, 1000, 1),
            node("b", 1000, 1000, 1),
            node("c", 1000, 1000, 1),
        ];
        let pods: Vec<Pod> = (0..6).map(|i| pod(&format!("p{i}"), 0, 0, None)).collect();
        let binds = schedule(&nodes, &pods);
        assert_eq!(binds.len(), 6);
        for n in ["a", "b", "c"] {
            assert_eq!(binds.iter().filter(|b| b.node == n).count(), 2, "{n}");
        }
    }

    #[test]
    fn bound_pods_count_toward_tie_break() {
        let nodes = vec![
            node("a", 1000, 1000, 1),
            node("b", 1000, 1000, 1),
            node("c", 1000, 1000, 1),
        ];
        let pods = vec![
            pod("x1", 0, 0, Some("a")),
            pod("x2", 0, 0, Some("a")),
            pod("x3", 0, 0, Some("b")),
            pod("n1", 0, 0, None),
            pod("n2", 0, 0, None),
        ];
        let binds = schedule(&nodes, &pods);
        // c is emptiest, then b and c tie at one Pod each; smallest name wins.
        assert_eq!(placed(&binds), vec![("n1", "c"), ("n2", "b")]);
    }

    #[test]
    fn score_beats_pod_count() {
        let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
        let pods = vec![
            pod("x1", 0, 0, Some("a")),
            pod("x2", 0, 0, Some("a")),
            pod("y1", 500, 500, Some("b")),
            pod("n1", 100, 100, None),
        ];
        // a has more Pods but more free capacity: score wins over the Pod count.
        assert_eq!(placed(&schedule(&nodes, &pods)), vec![("n1", "a")]);
    }

    #[test]
    fn terminal_pods_do_not_count_toward_tie_break() {
        let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
        let mut done = pod("x1", 0, 0, Some("a"));
        done.status.phase = PodPhase::Succeeded;
        let mut failed = pod("x2", 0, 0, Some("a"));
        failed.status.phase = PodPhase::Failed;
        let pods = vec![
            done,
            failed,
            pod("y1", 0, 0, Some("b")),
            pod("n1", 0, 0, None),
        ];
        // a holds only finished Pods, so it counts as empty and wins over b.
        assert_eq!(placed(&schedule(&nodes, &pods)), vec![("n1", "a")]);
    }

    #[test]
    fn table() {
        let a = || node("a", 1000, 1000, 11);
        let b = || node("b", 1000, 1000, 22);
        let mut not_ready = b();
        not_ready.status.ready = false;
        let mut cordoned = b();
        cordoned.spec.unschedulable = true;
        let mut done = pod("done", 900, 900, Some("a"));
        done.status.phase = PodPhase::Succeeded;
        let labeled = |name: &str, kv: &[(&str, &str)]| {
            let mut n = node(name, 1000, 1000, 1);
            n.metadata.labels = kv
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            n
        };
        let selecting = |kv: &[(&str, &str)]| {
            let mut p = pod("p", 1, 1, None);
            p.spec.node_selector = kv
                .iter()
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            p
        };
        type Case = (
            &'static str,
            Vec<Node>,
            Vec<Pod>,
            Vec<(&'static str, &'static str)>,
        );
        let cases: Vec<Case> = vec![
            (
                "tie goes to smallest name",
                vec![b(), a()],
                vec![pod("p", 1, 1, None)],
                vec![("p", "a")],
            ),
            (
                "least allocated wins",
                vec![a(), b()],
                vec![pod("x", 500, 500, Some("a")), pod("p", 1, 1, None)],
                vec![("p", "b")],
            ),
            (
                "not ready filtered",
                vec![a(), not_ready],
                vec![pod("x", 500, 500, Some("a")), pod("p", 1, 1, None)],
                vec![("p", "a")],
            ),
            (
                "unschedulable filtered",
                vec![a(), cordoned],
                vec![pod("x", 500, 500, Some("a")), pod("p", 1, 1, None)],
                vec![("p", "a")],
            ),
            (
                "exact fit allowed",
                vec![a()],
                vec![pod("p", 1000, 1000, None)],
                vec![("p", "a")],
            ),
            (
                "cpu does not fit",
                vec![a()],
                vec![pod("p", 1001, 1, None)],
                vec![],
            ),
            (
                "memory does not fit",
                vec![a()],
                vec![pod("p", 1, 1001, None)],
                vec![],
            ),
            (
                "terminal pods free capacity",
                vec![a()],
                vec![done, pod("p", 1000, 1000, None)],
                vec![("p", "a")],
            ),
            (
                "batch accounts for itself",
                vec![a()],
                vec![pod("p1", 600, 1, None), pod("p2", 600, 1, None)],
                vec![("p1", "a")],
            ),
            (
                "batch spreads",
                vec![a(), b()],
                vec![pod("p1", 100, 100, None), pod("p2", 100, 100, None)],
                vec![("p1", "a"), ("p2", "b")],
            ),
            // Same free CPU, different free memory: the name tie-break would pick "a".
            (
                "memory decides when cpu is equal",
                vec![a(), b()],
                vec![
                    pod("x", 500, 800, Some("a")),
                    pod("y", 500, 100, Some("b")),
                    pod("p", 1, 1, None),
                ],
                vec![("p", "b")],
            ),
            // Same free memory, different free CPU: the name tie-break would pick "a".
            (
                "cpu decides when memory is equal",
                vec![a(), b()],
                vec![
                    pod("x", 800, 500, Some("a")),
                    pod("y", 100, 500, Some("b")),
                    pod("p", 1, 1, None),
                ],
                vec![("p", "b")],
            ),
            (
                "selector match beats a better scored node",
                vec![
                    labeled("a", &[("disk", "hdd")]),
                    labeled("b", &[("disk", "ssd")]),
                ],
                vec![pod("x", 500, 500, Some("b")), selecting(&[("disk", "ssd")])],
                vec![("p", "b")],
            ),
            (
                "selector value mismatch",
                vec![labeled("a", &[("disk", "hdd")])],
                vec![selecting(&[("disk", "ssd")])],
                vec![],
            ),
            (
                "selector label missing",
                vec![labeled("a", &[("zone", "z1")])],
                vec![selecting(&[("disk", "ssd")])],
                vec![],
            ),
            (
                "selector needs every pair",
                vec![
                    labeled("a", &[("disk", "ssd")]),
                    labeled("b", &[("disk", "ssd"), ("zone", "z1")]),
                ],
                vec![selecting(&[("disk", "ssd"), ("zone", "z1")])],
                vec![("p", "b")],
            ),
            (
                "empty selector matches labeled node",
                vec![labeled("a", &[("disk", "ssd")])],
                vec![selecting(&[])],
                vec![("p", "a")],
            ),
            ("no nodes", vec![], vec![pod("p", 0, 0, None)], vec![]),
        ];
        for (name, nodes, pods, want) in cases {
            assert_eq!(placed(&schedule(&nodes, &pods)), want, "{name}");
        }
    }

    #[test]
    fn bind_carries_resource_versions() {
        let binds = schedule(&[node("a", 10, 10, 42)], &[pod("p", 1, 1, None)]);
        assert_eq!(
            binds,
            vec![Bind {
                pod: "p".into(),
                pod_resource_version: 7,
                node: "a".into(),
                node_resource_version: 42
            }]
        );
    }

    /// splitmix64: deterministic, seedable, no dependency.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    /// Property: no Node gains a Pod beyond its capacity, only eligible Nodes
    /// are chosen, a Pod left unbound fits on no eligible Node its selector matches, every bound Pod's selector matches its Node, and input order
    /// does not change the result.
    #[test]
    fn random_never_overcommits() {
        for seed in 0..2000 {
            let mut r = Rng(seed);
            let nodes: Vec<Node> = (0..r.below(5))
                .map(|i| {
                    let mut n = node(&format!("n{i}"), r.below(2000), r.below(2000), r.next());
                    n.status.ready = r.below(5) != 0;
                    n.spec.unschedulable = r.below(5) == 0;
                    for k in 0..3 {
                        if r.below(2) == 0 {
                            n.metadata
                                .labels
                                .insert(format!("k{k}"), format!("v{}", r.below(2)));
                        }
                    }
                    n
                })
                .collect();
            let mut pods: Vec<Pod> = (0..r.below(12))
                .map(|i| {
                    // Pre-bound Pods may already overcommit (or name a missing Node).
                    let on = (r.below(3) == 0).then(|| format!("n{}", r.below(6)));
                    let mut p = pod(&format!("p{i}"), r.below(800), r.below(800), on.as_deref());
                    if r.below(6) == 0 {
                        p.status.phase = PodPhase::Failed;
                    }
                    for k in 0..3 {
                        if r.below(4) == 0 {
                            p.spec
                                .node_selector
                                .insert(format!("k{k}"), format!("v{}", r.below(2)));
                        }
                    }
                    p
                })
                .collect();
            let binds = schedule(&nodes, &pods);

            for n in &nodes {
                let name = &n.metadata.name;
                let total = |only_existing: bool| {
                    pods.iter()
                        .filter(|p| consumes(p))
                        .filter(|p| {
                            p.spec.node_name.as_ref() == Some(name)
                                || (!only_existing
                                    && binds
                                        .iter()
                                        .any(|b| b.pod == p.metadata.name && &b.node == name))
                        })
                        .fold((0, 0), |s, p| (s.0 + request(p).0, s.1 + request(p).1))
                };
                let (cap, all) = (
                    (
                        n.spec.capacity.cpu_millis as u128,
                        n.spec.capacity.memory_bytes as u128,
                    ),
                    total(false),
                );
                if all != total(true) {
                    for b in binds.iter().filter(|b| &b.node == name) {
                        let p = pods.iter().find(|p| p.metadata.name == b.pod).unwrap();
                        assert!(
                            selects(p, n),
                            "seed {seed}: {} ignores selector of {}",
                            name,
                            b.pod
                        );
                    }
                    assert!(
                        n.status.ready && !n.spec.unschedulable,
                        "seed {seed}: ineligible {name} chosen"
                    );
                    assert!(
                        all.0 <= cap.0 && all.1 <= cap.1,
                        "seed {seed}: {name} overcommitted"
                    );
                }
                // Completeness: no unbound pending Pod fits in what is left.
                if n.status.ready && !n.spec.unschedulable {
                    for p in pods
                        .iter()
                        .filter(|p| p.spec.node_name.is_none() && consumes(p))
                    {
                        if binds.iter().all(|b| b.pod != p.metadata.name) && selects(p, n) {
                            let q = request(p);
                            assert!(
                                all.0 + q.0 > cap.0 || all.1 + q.1 > cap.1,
                                "seed {seed}: {} fits on {name}",
                                p.metadata.name
                            );
                        }
                    }
                }
            }
            for b in &binds {
                let n = nodes.iter().find(|n| n.metadata.name == b.node).unwrap();
                assert_eq!(
                    b.node_resource_version, n.metadata.resource_version,
                    "seed {seed}"
                );
            }

            let mut shuffled_nodes = nodes.clone();
            shuffled_nodes.reverse();
            pods.reverse();
            assert_eq!(
                schedule(&shuffled_nodes, &pods),
                binds,
                "seed {seed}: order-dependent"
            );
        }
    }
}
