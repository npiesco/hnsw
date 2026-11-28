//! `nearest_filtered_by` walks the same graph with the caller's distance:
//! given the metric's own distance it returns exactly what
//! `nearest_filtered` returns, and every distance it takes comes from the
//! caller's measure, never from the index's metric.

use std::sync::atomic::{AtomicUsize, Ordering};

use hnsw::{Hnsw, HnswRuntime, Searcher};
use rand::{Rng, SeedableRng};
use rand_pcg::Pcg64;
use space::{Metric, Neighbor};

struct CountingEuclidean {
    calls: AtomicUsize,
}

impl Metric<Vec<f32>> for &CountingEuclidean {
    type Unit = u64;
    fn distance(&self, a: &Vec<f32>, b: &Vec<f32>) -> u64 {
        self.calls.fetch_add(1, Ordering::Relaxed);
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

const DIM: usize = 8;
const N: usize = 3000;
const EF: usize = 32;

fn corpus(seed: u64, n: usize) -> Vec<Vec<f32>> {
    let mut rng = Pcg64::seed_from_u64(seed);
    (0..n)
        .map(|_| (0..DIM).map(|_| rng.gen_range(-1.0f32..1.0f32)).collect())
        .collect()
}

fn odd(id: usize) -> bool {
    id % 2 == 1
}

#[test]
fn the_metrics_own_distance_walks_exactly_as_nearest_filtered() {
    let metric = CountingEuclidean {
        calls: AtomicUsize::new(0),
    };
    let features = corpus(7, N);
    let mut searcher = Searcher::default();
    let mut hnsw: Hnsw<&CountingEuclidean, Vec<f32>, Pcg64, 12, 24> =
        Hnsw::new_params_and_prng(&metric, Default::default(), Pcg64::seed_from_u64(42));
    let mut runtime: HnswRuntime<&CountingEuclidean, Vec<f32>, Pcg64> =
        HnswRuntime::new_params_and_prng(
            &metric,
            12,
            24,
            Default::default(),
            Pcg64::seed_from_u64(42),
        );
    for feature in &features {
        hnsw.insert(feature.clone(), &mut searcher);
        runtime.insert(feature.clone(), &mut searcher);
    }
    metric.calls.store(0, Ordering::Relaxed);
    for (q, query) in corpus(11, 50).iter().enumerate() {
        let filter: &dyn Fn(usize) -> bool = if q % 2 == 0 { &|_| true } else { &odd };
        let blank = Neighbor {
            index: !0,
            distance: !0,
        };
        let (mut a, mut b, mut c, mut d) = ([blank; EF], [blank; EF], [blank; EF], [blank; EF]);
        let by_metric = hnsw
            .nearest_filtered(query, EF, &mut searcher, &mut a, filter)
            .to_vec();
        let metric_calls = metric.calls.swap(0, Ordering::Relaxed);
        let measured = AtomicUsize::new(0);
        let measure = |node: usize| {
            measured.fetch_add(1, Ordering::Relaxed);
            euclid(query, hnsw.feature(node))
        };
        let by_caller = hnsw
            .nearest_filtered_by(&measure, EF, &mut searcher, &mut b, filter)
            .to_vec();
        assert_eq!(by_caller, by_metric, "query {q}: const index");
        assert_eq!(
            metric.calls.swap(0, Ordering::Relaxed),
            0,
            "query {q}: the walk used the metric"
        );
        assert_eq!(
            measured.load(Ordering::Relaxed),
            metric_calls,
            "query {q}: one measure per distance"
        );
        assert!(by_caller.iter().all(|n| filter(n.index)));

        let by_metric = runtime
            .nearest_filtered(query, EF, &mut searcher, &mut c, filter)
            .to_vec();
        metric.calls.swap(0, Ordering::Relaxed);
        let measure = |node: usize| euclid(query, runtime.feature(node));
        let by_caller = runtime
            .nearest_filtered_by(&measure, EF, &mut searcher, &mut d, filter)
            .to_vec();
        assert_eq!(by_caller, by_metric, "query {q}: runtime index");
        assert_eq!(
            metric.calls.swap(0, Ordering::Relaxed),
            0,
            "query {q}: the runtime walk used the metric"
        );
    }
}

#[test]
fn the_callers_measure_decides_the_walk() {
    let metric = CountingEuclidean {
        calls: AtomicUsize::new(0),
    };
    let features = corpus(3, N);
    let mut searcher = Searcher::default();
    let mut hnsw: Hnsw<&CountingEuclidean, Vec<f32>, Pcg64, 12, 24> =
        Hnsw::new_params_and_prng(&metric, Default::default(), Pcg64::seed_from_u64(42));
    for feature in &features {
        hnsw.insert(feature.clone(), &mut searcher);
    }
    let queries = corpus(5, 2);
    let blank = Neighbor {
        index: !0,
        distance: !0,
    };
    let (mut a, mut b) = ([blank; EF], [blank; EF]);
    let toward_second = hnsw
        .nearest_filtered(&queries[1], EF, &mut searcher, &mut a, &|_| true)
        .to_vec();
    let measure = |node: usize| euclid(&queries[1], hnsw.feature(node));
    let walked = hnsw
        .nearest_filtered_by(&measure, EF, &mut searcher, &mut b, &|_| true)
        .to_vec();
    assert_eq!(walked, toward_second);
    let mut first = [blank; EF];
    let toward_first = hnsw.nearest_filtered(&queries[0], EF, &mut searcher, &mut first, &|_| true);
    assert_ne!(walked, toward_first.to_vec());
}
