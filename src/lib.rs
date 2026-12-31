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

use fleetr_api::types::{Node, Pod, PodPhase, ReplicaSyncState, Volume, VolumeClaim};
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

/// Weight of one locality hint point (see [`schedule_with_volumes`]).
const LOCALITY_WEIGHT: i128 = 10;

/// Locality component of one Volume for one Node, in hint points times
/// [`LOCALITY_WEIGHT`]. Mirrors fleetr-volume's locality hints (healthy
/// current = 100, minus lag, corrupt = 0), with two adaptations to the
/// reported status: a `CatchingUp` replica caps at 99 so it never ties an
/// in-sync one, and a diverged or corrupt replica scores -100 instead of 0
/// so it loses to a healthy Node holding no replica at equal load (the
/// volume stays readable through the share, so this is a preference, never
/// a filter). A Node holding no replica of the Volume scores 0.
fn volume_locality(volume: &Volume, node: &str) -> i128 {
    let newest = volume
        .status
        .replicas
        .iter()
        .map(|r| r.generation)
        .max()
        .unwrap_or(0);
    volume
        .status
        .replicas
        .iter()
        .filter(|r| r.node == node)
        .map(|r| {
            let lag = newest.saturating_sub(r.generation) as i128;
            let hint = if r.corrupt_extents > 0 || r.state == ReplicaSyncState::Diverged {
                -100
            } else if r.state == ReplicaSyncState::InSync {
                100
            } else {
                (99 - lag).max(1)
            };
            hint * LOCALITY_WEIGHT
        })
        // Duplicate entries for one Node: the best report wins, so the
        // result does not depend on entry order.
        .max()
        .unwrap_or(0)
}

/// Total locality component of `pod` on `node`: the sum over its claims
/// bound to a Volume present in `volumes`. Unbound claims, claims naming a
/// missing Volume, and Volumes with no reported replicas contribute 0 to
/// every Node (no penalty), so such Pods schedule exactly as without
/// volumes. `claims` is the snapshot for the Pods' namespace: claim names
/// in `PodSpec.volume_claims` are looked up in it by name.
fn locality(pod: &Pod, node: &str, volumes: &[Volume], claims: &[VolumeClaim]) -> i128 {
    pod.spec
        .volume_claims
        .iter()
        .filter_map(|name| claims.iter().find(|c| &c.metadata.name == name))
        .filter_map(|claim| claim.spec.volume_name.as_deref())
        .filter_map(|name| volumes.iter().find(|v| v.metadata.name == name))
        .map(|volume| volume_locality(volume, node))
        .sum()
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
    schedule_with_volumes(nodes, pods, &[], &[])
}

/// [`schedule`] plus a Volume replica locality component in the score.
///
/// Filter and tie-breaking are unchanged; locality is a preference, never a
/// filter, so a Pod still binds away from its replicas when no replica Node
/// fits. The total score is the least-allocated score (0..=2000: free share
/// per mille summed over cpu and memory) plus, per claim bound to a known
/// Volume, the locality component of that Volume on the Node:
///
/// - in-sync replica, no corrupt extents: +1000 (hint 100 x weight 10);
/// - catching-up replica: +(99 - lag, floored at 1) x 10, where lag is the
///   newest reported generation of the Volume minus this replica's;
/// - diverged replica, or any corrupt extents: -1000;
/// - no replica on the Node, unbound claim, missing Volume, or a Volume
///   with no reported replicas: 0.
///
/// So one in-sync replica can outweigh up to half the least-allocated
/// range: it beats a moderately emptier non-replica Node, but a nearly
/// full replica Node still loses to an empty one. Multiple bound claims
/// sum, so a Node holding replicas of several mounted Volumes scores
/// higher than one holding a single replica.
pub fn schedule_with_volumes(
    nodes: &[Node],
    pods: &[Pod],
    volumes: &[Volume],
    claims: &[VolumeClaim],
) -> Vec<Bind> {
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
                (after.0 <= cap.0 && after.1 <= cap.1).then(|| {
                    let total = score(cap, after) as i128
                        + locality(pod, &n.metadata.name, volumes, claims);
                    (total, c, n, after)
                })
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
    use fleetr_api::types::{
        AccessMode, Container, NodeSpec, ObjectMeta, Resources, VolumeClaimSpec,
        VolumeReplicaStatus, VolumeSpec, VolumeStatus,
    };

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

    fn replica(
        node: &str,
        state: ReplicaSyncState,
        generation: u64,
        corrupt: u64,
    ) -> VolumeReplicaStatus {
        VolumeReplicaStatus {
            node: node.into(),
            state,
            generation,
            corrupt_extents: corrupt,
        }
    }

    fn volume(name: &str, replicas: Vec<VolumeReplicaStatus>) -> Volume {
        Volume {
            metadata: ObjectMeta {
                name: name.into(),
                ..Default::default()
            },
            spec: VolumeSpec {
                size_bytes: 1,
                replicas: 3,
                access_mode: AccessMode::ReadWriteMany,
                nodes: None,
            },
            status: VolumeStatus {
                ready: false,
                replicas,
            },
        }
    }

    fn claim(name: &str, volume_name: Option<&str>) -> VolumeClaim {
        VolumeClaim {
            metadata: ObjectMeta {
                name: name.into(),
                ..Default::default()
            },
            spec: VolumeClaimSpec {
                size_bytes: 1,
                access_mode: AccessMode::ReadWriteMany,
                volume_name: volume_name.map(Into::into),
            },
        }
    }

    fn mounting(name: &str, claims: &[&str]) -> Pod {
        let mut p = pod(name, 100, 100, None);
        p.spec.volume_claims = claims.iter().map(|c| c.to_string()).collect();
        p
    }

    #[test]
    fn in_sync_replica_beats_emptier_non_replica() {
        // b holds an in-sync replica but is 40% full; a is empty. Without
        // locality a wins on least-allocated; +1000 locality flips it to b.
        // Removing the locality component makes this fail.
        let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
        let pods = vec![pod("x", 400, 400, Some("b")), mounting("p", &["data"])];
        let volumes = vec![volume(
            "vol",
            vec![replica("b", ReplicaSyncState::InSync, 10, 0)],
        )];
        let claims = vec![claim("data", Some("vol"))];
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "b")]
        );
        // Control: the same snapshot without volumes binds the empty Node.
        assert_eq!(placed(&schedule(&nodes, &pods)), vec![("p", "a")]);
    }

    #[test]
    fn nearly_full_replica_node_loses_to_empty() {
        // Locality is a preference, not a filter or an override: b at 95%
        // full scores ~100 + 1000, still below empty a at ~1800.
        let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
        let pods = vec![pod("x", 850, 850, Some("b")), mounting("p", &["data"])];
        let volumes = vec![volume(
            "vol",
            vec![replica("b", ReplicaSyncState::InSync, 10, 0)],
        )];
        let claims = vec![claim("data", Some("vol"))];
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "a")]
        );
    }

    #[test]
    fn corrupt_or_diverged_replica_loses_to_healthy_non_replica() {
        // a holds the bad replica and is emptier than b; the -1000 penalty
        // must still send the Pod to b. Both corrupt extents on an in-sync
        // replica and a diverged replica count as bad.
        for bad in [
            replica("a", ReplicaSyncState::InSync, 10, 3),
            replica("a", ReplicaSyncState::Diverged, 10, 0),
        ] {
            let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
            let pods = vec![pod("x", 400, 400, Some("b")), mounting("p", &["data"])];
            let volumes = vec![volume("vol", vec![bad])];
            let claims = vec![claim("data", Some("vol"))];
            assert_eq!(
                placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
                vec![("p", "b")]
            );
        }
        // But it is never a filter: with only the corrupt Node fitting, the
        // Pod still binds there.
        let nodes = vec![node("a", 1000, 1000, 1)];
        let pods = vec![mounting("p", &["data"])];
        let volumes = vec![volume(
            "vol",
            vec![replica("a", ReplicaSyncState::Diverged, 10, 0)],
        )];
        let claims = vec![claim("data", Some("vol"))];
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "a")]
        );
    }

    #[test]
    fn catching_up_replica_scores_between_in_sync_and_none() {
        // a: catching up, lag 50 behind b's in-sync replica. b is fuller,
        // so least-allocated alone picks a; in-sync +1000 on b must beat
        // catching-up +(99-50)*10 = +490 on a.
        let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
        let pods = vec![pod("x", 200, 200, Some("b")), mounting("p", &["data"])];
        let volumes = vec![volume(
            "vol",
            vec![
                replica("a", ReplicaSyncState::CatchingUp, 50, 0),
                replica("b", ReplicaSyncState::InSync, 100, 0),
            ],
        )];
        let claims = vec![claim("data", Some("vol"))];
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "b")]
        );
        // And a catching-up replica alone still beats an emptier
        // non-replica Node when the lag is small: a is 40% full with a
        // lag-0 catching-up replica (+990), b is empty.
        let pods = vec![pod("x", 400, 400, Some("a")), mounting("p", &["data"])];
        let volumes = vec![volume(
            "vol",
            vec![replica("a", ReplicaSyncState::CatchingUp, 100, 0)],
        )];
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "a")]
        );
    }

    #[test]
    fn unbound_or_missing_volume_schedules_exactly_as_today() {
        // Every no-locality shape must reproduce plain schedule() bit for
        // bit, including tie-breaking: unbound claim, claim bound to a
        // missing Volume, Volume with no reported replicas, and a claim
        // name absent from the snapshot.
        let nodes = vec![
            node("a", 1000, 1000, 1),
            node("b", 1000, 1000, 1),
            node("c", 1000, 1000, 1),
        ];
        let pods = vec![
            pod("x", 300, 300, Some("a")),
            mounting("p1", &["data"]),
            mounting("p2", &["data"]),
        ];
        let want = schedule(&nodes, &pods);
        assert_eq!(want.len(), 2);
        let cases: Vec<(Vec<Volume>, Vec<VolumeClaim>)> = vec![
            (vec![], vec![claim("data", None)]),
            (vec![], vec![claim("data", Some("gone"))]),
            (
                vec![volume("vol", vec![])],
                vec![claim("data", Some("vol"))],
            ),
            (vec![], vec![]),
        ];
        for (volumes, claims) in cases {
            assert_eq!(
                schedule_with_volumes(&nodes, &pods, &volumes, &claims),
                want
            );
        }
    }

    #[test]
    fn multiple_claims_sum_locality() {
        // a holds a replica of one mounted Volume, b of both; b is fuller
        // by enough that one replica would not flip it, but two do.
        let nodes = vec![node("a", 1000, 1000, 1), node("b", 1000, 1000, 1)];
        let pods = vec![
            pod("x", 400, 400, Some("b")),
            mounting("p", &["data", "logs"]),
        ];
        let volumes = vec![
            volume("vol1", vec![replica("a", ReplicaSyncState::InSync, 1, 0)]),
            volume("vol2", vec![replica("b", ReplicaSyncState::InSync, 1, 0)]),
        ];
        let claims = vec![claim("data", Some("vol1")), claim("logs", Some("vol2"))];
        // a: 1800 + 1000; b: 1000 + 1000 -> a wins with one replica each.
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "a")]
        );
        // Give b a replica of vol1 too: b gains another +1000 and wins.
        let volumes = vec![
            volume(
                "vol1",
                vec![
                    replica("a", ReplicaSyncState::InSync, 1, 0),
                    replica("b", ReplicaSyncState::InSync, 1, 0),
                ],
            ),
            volume("vol2", vec![replica("b", ReplicaSyncState::InSync, 1, 0)]),
        ];
        assert_eq!(
            placed(&schedule_with_volumes(&nodes, &pods, &volumes, &claims)),
            vec![("p", "b")]
        );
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
