//! `nearest_widening_by` is one walk whose beam follows its answer: it starts
//! at `max(k, ef)`, doubles while a doubling still changes the nearest `k`,
//! and resumes the same traversal each time, so no node is measured twice.

use std::cell::RefCell;
use std::collections::HashSet;

use hnsw::{Hnsw, Searcher};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;
use space::{Metric, Neighbor};

struct Euclidean;

impl Metric<Vec<f32>> for Euclidean {
    type Unit = u64;
    fn distance(&self, a: &Vec<f32>, b: &Vec<f32>) -> u64 {
        euclid(a, b)
    }
}

fn euclid(a: &[f32], b: &[f32]) -> u64 {
    a.iter()
        .zip(b)
        .map(|(&a, &b)| (a - b).powi(2))
        .sum::<f32>()
        .sqrt()
        .to_bits() as u64
}

const DIM: usize = 16;
const N: usize = 4000;
const EF: usize = 16;
const K: usize = 10;
const QUERIES: usize = 60;

fn corpus(seed: u64, n: usize) -> Vec<Vec<f32>> {
    let mut rng = Pcg64::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..DIM).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect())
        .collect()
}

fn odd(id: usize) -> bool {
    id % 2 == 1
}

type Graph = Hnsw<Euclidean, Vec<f32>, Pcg64, 12, 24>;

fn graph(features: &[Vec<f32>]) -> Graph {
    let mut searcher = Searcher::default();
    let mut hnsw: Graph =
        Hnsw::new_params_and_prng(Euclidean, Default::default(), Pcg64::seed_from_u64(42));
    for feature in features {
        hnsw.insert(feature.clone(), &mut searcher);
    }
    hnsw
}

fn exact(features: &[Vec<f32>], query: &[f32], filter: &dyn Fn(usize) -> bool) -> Vec<usize> {
    let mut all: Vec<(u64, usize)> = features
        .iter()
        .enumerate()
        .filter(|(index, _)| filter(*index))
        .map(|(index, feature)| (euclid(query, feature), index))
        .collect();
    all.sort();
    all.into_iter().take(K).map(|(_, index)| index).collect()
}

/// How many times a walk may measure each node: once in the zero layer and
/// once in each upper layer the node is in, whose descent forgets what the
/// layer above measured.
fn measure_budget(hnsw: &Graph) -> Vec<usize> {
    let mut budget = vec![1; hnsw.len()];
    for level in 1..hnsw.layers() {
        for item in 0..hnsw.layer_len(level) {
            budget[hnsw.layer_item_id(level, item)] += 1;
        }
    }
    budget
}

#[test]
fn a_widening_walk_measures_no_zero_layer_node_twice_and_holds_only_accepted_nodes_nearest_first() {
    let features = corpus(7, N);
    let hnsw = graph(&features);
    let budget = measure_budget(&hnsw);
    let mut searcher = Searcher::default();
    for (q, query) in corpus(11, QUERIES).iter().enumerate() {
        let filter: &dyn Fn(usize) -> bool = if q % 2 == 0 { &|_| true } else { &odd };
        let measured = RefCell::new(vec![0usize; N]);
        let measure = |node: usize| {
            let mut counts = measured.borrow_mut();
            counts[node] += 1;
            assert!(
                counts[node] <= budget[node],
                "query {q}: node {node} measured {} times, more than its {} layers",
                counts[node],
                budget[node]
            );
            euclid(query, hnsw.feature(node))
        };
        let (held, beam) = hnsw.nearest_widening_by(&measure, K, EF, &mut searcher, filter);
        assert!(
            beam >= 2 * K.max(EF),
            "query {q}: the walk widened at least once (beam {beam})"
        );
        assert!(
            held.len() <= beam,
            "query {q}: the beam holds at most itself"
        );
        assert!(held.len() >= K, "query {q}: the walk found its k");
        assert!(
            held.iter().all(|n| filter(n.index)),
            "query {q}: only accepted nodes"
        );
        assert!(
            held.windows(2).all(|w| w[0].distance <= w[1].distance),
            "query {q}: nearest first"
        );
        let distinct = measured.borrow().iter().filter(|&&c| c > 0).count();
        assert!(
            distinct < N,
            "query {q}: the walk measured {distinct} of {N} nodes"
        );
    }
}

#[test]
fn a_widening_walk_recalls_at_least_the_fixed_beam_it_starts_from() {
    let features = corpus(3, N);
    let hnsw = graph(&features);
    let mut searcher = Searcher::default();
    let (mut fixed_hits, mut widened_hits) = (0usize, 0usize);
    for (q, query) in corpus(5, QUERIES).iter().enumerate() {
        let filter: &dyn Fn(usize) -> bool = if q % 2 == 0 { &|_| true } else { &odd };
        let truth: HashSet<usize> = exact(&features, query, filter).into_iter().collect();
        let measure = |node: usize| euclid(query, hnsw.feature(node));
        let blank = Neighbor {
            index: !0,
            distance: !0,
        };
        let mut dest = [blank; EF];
        let fixed = hnsw
            .nearest_filtered_by(&measure, EF, &mut searcher, &mut dest, filter)
            .to_vec();
        fixed_hits += fixed
            .iter()
            .take(K)
            .filter(|n| truth.contains(&n.index))
            .count();
        let (widened, _) = hnsw.nearest_widening_by(&measure, K, EF, &mut searcher, filter);
        widened_hits += widened
            .iter()
            .take(K)
            .filter(|n| truth.contains(&n.index))
            .count();
    }
    assert!(
        widened_hits >= fixed_hits,
        "widened recall {widened_hits} below the fixed beam's {fixed_hits} of {}",
        K * QUERIES
    );
}

#[test]
fn a_graph_smaller_than_the_beam_is_walked_whole() {
    let features = corpus(9, EF / 2);
    let hnsw = graph(&features);
    let mut searcher = Searcher::default();
    let query = &corpus(13, 1)[0];
    let measure = |node: usize| euclid(query, hnsw.feature(node));
    let (held, _) = hnsw.nearest_widening_by(&measure, K, EF, &mut searcher, &|_| true);
    let mut every: Vec<usize> = held.iter().map(|n| n.index).collect();
    every.sort();
    assert_eq!(every, (0..features.len()).collect::<Vec<_>>());
}
