use alloc::vec::Vec;
use space::Neighbor;

/// The nodes of `nearest`, nearest first, a new node links to: at most `capacity`, each nearer to the new node than to
/// any chosen before it (Algorithm 4 of Malkov & Yashunin, which Algorithm 1 applies to the new node as it does to a
/// full list). Its nearest alone would spend every link of a node inside a cluster of more members than it has slots,
/// and no walk that enters another cluster would come to it.
pub(crate) fn select_links<U: Copy + Ord>(
    nearest: &[Neighbor<U>],
    capacity: usize,
    between: impl Fn(usize, usize) -> U,
) -> Vec<usize> {
    let mut chosen: Vec<usize> = Vec::with_capacity(capacity);
    for near in nearest {
        if chosen.len() == capacity {
            break;
        }
        if chosen
            .iter()
            .all(|&other| near.distance < between(near.index, other))
        {
            chosen.push(near.index);
        }
    }
    chosen
}

/// Keep diverse links first, then fill unused base-layer slots with the nearest
/// candidates that the diversity test passed over.
pub(crate) fn select_base_links<U: Copy + Ord>(
    nearest: &[Neighbor<U>],
    capacity: usize,
    between: impl Fn(usize, usize) -> U,
) -> Vec<usize> {
    let mut chosen = select_links(nearest, capacity, between);
    for near in nearest {
        if chosen.len() == capacity {
            break;
        }
        if !chosen.contains(&near.index) {
            chosen.push(near.index);
        }
    }
    chosen
}
