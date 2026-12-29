use hnsw::{Hnsw, Params, Searcher};
use rand_chacha::ChaCha8Rng;
use rand_core::SeedableRng;
use space::{Metric, Neighbor};

struct SquaredL2;

impl Metric<Vec<f32>> for SquaredL2 {
    type Unit = u64;

    fn distance(&self, a: &Vec<f32>, b: &Vec<f32>) -> Self::Unit {
        a.iter()
            .zip(b)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f32>()
            .to_bits()
            .into()
    }
}

fn vectors(count: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut state = seed;
    let mut next = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (u32::MAX >> 1) as f32) * 2.0 - 1.0
    };
    (0..count)
        .map(|_| (0..128).map(|_| next()).collect())
        .collect()
}

#[test]
fn uniform_corpus_recall_meets_the_floor_at_the_default_search_width() {
    const K: usize = 10;
    let data = vectors(20_000, 7);
    let mut hnsw = Hnsw::<SquaredL2, Vec<f32>, ChaCha8Rng, 16, 32>::new_params_and_prng(
        SquaredL2,
        Params::new().ef_construction(200),
        ChaCha8Rng::seed_from_u64(42),
    );
    let mut searcher = Searcher::default();
    for vector in &data {
        hnsw.insert(vector.clone(), &mut searcher);
    }

    let queries = vectors(50, 0xC0FFEE);
    let mut hits = 0;
    let mut found = [Neighbor {
        index: usize::MAX,
        distance: u64::MAX,
    }; K];
    for query in &queries {
        let mut exact: Vec<_> = data
            .iter()
            .enumerate()
            .map(|(index, vector)| (SquaredL2.distance(vector, query), index))
            .collect();
        exact.sort_unstable();
        let neighbors = hnsw.nearest(query, 128, &mut searcher, &mut found);
        hits += neighbors
            .iter()
            .filter(|neighbor| exact[..K].iter().any(|&(_, index)| index == neighbor.index))
            .count();
    }
    let recall = hits as f64 / (K * queries.len()) as f64;
    assert!(recall >= 0.79, "top-{K} recall {recall:.4} is below 0.79");
    println!("top-{K} recall = {recall:.4}");
}
