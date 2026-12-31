pub mod color;
pub mod weights;

use rand::{distributions::WeightedIndex, prelude::*};
use color::LAB;
use weights::WeightFn;

#[cfg(target_arch = "wasm32")]
use {
    wasm_bindgen::{prelude::*, JsCast},
    web_sys::{CanvasRenderingContext2d, HtmlCanvasElement},
    weights::{Mood, resolve_mood},
    color::{RGB, HSL},
    serde_derive::Serialize,
};

#[cfg(not(target_arch = "wasm32"))]
use {
    std::cmp,
    crossbeam_utils::thread,
};

pub type Pixels = Vec<LAB>;

/// Recalculates the means using a weight function with 4-way unrolled accumulators
fn recal_means(colors: &Vec<LAB>, weight: WeightFn) -> LAB {
    let mut w0 = 0.0f32;
    let mut w1 = 0.0f32;
    let mut w2 = 0.0f32;
    let mut w3 = 0.0f32;
    let mut l0 = 0.0f32;
    let mut l1 = 0.0f32;
    let mut l2 = 0.0f32;
    let mut l3 = 0.0f32;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut b0 = 0.0f32;
    let mut b1 = 0.0f32;
    let mut b2 = 0.0f32;
    let mut b3 = 0.0f32;

    let mut chunks = colors.chunks_exact(4);
    for chunk in &mut chunks {
        let cw0 = weight(&chunk[0]);
        let cw1 = weight(&chunk[1]);
        let cw2 = weight(&chunk[2]);
        let cw3 = weight(&chunk[3]);
        w0 += cw0;
        w1 += cw1;
        w2 += cw2;
        w3 += cw3;
        l0 += cw0 * chunk[0].l;
        l1 += cw1 * chunk[1].l;
        l2 += cw2 * chunk[2].l;
        l3 += cw3 * chunk[3].l;
        a0 += cw0 * chunk[0].a;
        a1 += cw1 * chunk[1].a;
        a2 += cw2 * chunk[2].a;
        a3 += cw3 * chunk[3].a;
        b0 += cw0 * chunk[0].b;
        b1 += cw1 * chunk[1].b;
        b2 += cw2 * chunk[2].b;
        b3 += cw3 * chunk[3].b;
    }

    let mut w_sum = (w0 + w1) + (w2 + w3);
    let mut l_sum = (l0 + l1) + (l2 + l3);
    let mut a_sum = (a0 + a1) + (a2 + a3);
    let mut b_sum = (b0 + b1) + (b2 + b3);

    for col in chunks.remainder() {
        let w = weight(col);
        w_sum += w;
        l_sum += w * col.l;
        a_sum += w * col.a;
        b_sum += w * col.b;
    }

    LAB {
        l: l_sum / w_sum,
        a: a_sum / w_sum,
        b: b_sum / w_sum,
    }
}

#[cfg(target_arch = "wasm32")]
fn find_clusters(pixels: &Pixels, pixel_chromas: &[f32], means: &Pixels, k: usize) -> Vec<Pixels> {
    let mean_chromas: Vec<f32> = means.iter().map(LAB::chroma).collect();
    let cap = pixels.len() / k.max(1);
    let mut clusters: Vec<Pixels> = (0..k).map(|_| Vec::with_capacity(cap)).collect();

    for (color, &xc1) in pixels.iter().zip(pixel_chromas.iter()) {
        clusters[color.nearest_with_chromas(xc1, means, &mean_chromas).0].push(color.clone());
    }

    clusters
}

#[cfg(not(target_arch = "wasm32"))]
fn find_clusters(pixels: &Pixels, pixel_chromas: &[f32], means: &Pixels, k: usize) -> Vec<Pixels> {
    const NUM_THREADS: usize = 5;

    let num_pixels = pixels.len();
    let sample_size = num_pixels / NUM_THREADS;
    let mean_chromas: Vec<f32> = means.iter().map(LAB::chroma).collect();
    let mean_chromas_ref = mean_chromas.as_slice();
    let mut clusters: Vec<Pixels> = vec![Vec::new(); k];

    thread::scope(|s| {
        let mut threads = Vec::with_capacity(NUM_THREADS);

        // Data parallelism where each thread operates on a sample of data
        for i in 0..NUM_THREADS {
            let start = i * sample_size;
            let end = cmp::min(start + sample_size, num_pixels);
            let chunk_cap = (end - start) / k.max(1);

            // Each thread is responsible in finding the nearest cluster mean for each point in the sample (map phase)
            threads.push(s.spawn(move |_| {
                let mut local: Vec<Vec<LAB>> =
                    (0..k).map(|_| Vec::with_capacity(chunk_cap)).collect();
                for pixel_idx in start..end {
                    let color = &pixels[pixel_idx];
                    let idx = color
                        .nearest_with_chromas(pixel_chromas[pixel_idx], means, mean_chromas_ref)
                        .0;
                    local[idx].push(color.clone());
                }
                local
            }));
        }

        // Results from each thread is combined (or reduced)
        for t in threads {
            let mut mid_clusters = t.join().unwrap();
            for (i, cluster) in mid_clusters.iter_mut().enumerate() {
                clusters[i].append(cluster);
            }
        }
    })
    .unwrap();

    clusters
}

/// Parallelized K-means++ clustering to create the palette from pixels
pub fn pigments_pixels(pixels: &Pixels, k: u8, weight: WeightFn, max_iter: Option<u16>) -> Vec<(LAB, f32)> {
    // Values referenced from https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
    const TOLERANCE: f32 = 1e-4;
    const MAX_ITER: u16 = 300;

    let mut rng = rand::thread_rng();
    let k = k as usize;

    // Precompute pixel chromas once across K-means++ initialization and all clustering iterations
    let pixel_chromas: Vec<f32> = pixels.iter().map(LAB::chroma).collect();

    // Randomly pick the starting cluster center
    let first_idx: usize = rng.gen_range(0, pixels.len());
    let mut means: Pixels = Vec::with_capacity(k);
    means.push(pixels[first_idx].clone());

    // Maintain squared distance to the nearest chosen center incrementally in O(N * k)
    let mut distances: Vec<f64> = vec![f64::INFINITY; pixels.len()];

    // Pick the remaining (k-1) means
    for step in 0..(k - 1) {
        let last_mean = means.last().unwrap();
        let last_chroma = last_mean.chroma();

        for (idx, (color, &xc1)) in pixels.iter().zip(pixel_chromas.iter()).enumerate() {
            let xsc = 1.0 + 0.045 * xc1;
            let xsh = 1.0 + 0.015 * xc1;
            let d2 = color.distance_sq_checked(xc1, xsc, xsh * xsh, last_mean, last_chroma);
            if step == 0 || d2 < distances[idx] {
                distances[idx] = d2;
            }
        }

        // Create a weighted distribution based on distance^2
        // If error occurs, return the means already found
        let dist = match WeightedIndex::new(&distances) {
            Ok(t) => t,
            Err(_) => {
                // Calculate the dominance of each color
                let mean_chromas: Vec<f32> = means.iter().map(LAB::chroma).collect();
                let mut palette: Vec<(LAB, f32)> = means.iter().map(|c| (c.clone(), 0.0)).collect();

                let len = pixels.len() as f32;
                for (color, &xc1) in pixels.iter().zip(pixel_chromas.iter()) {
                    let near = color.nearest_with_chromas(xc1, &means, &mean_chromas).0;
                    palette[near].1 += 1.0 / len;
                }

                return palette;
            }
        };

        // Using the distances^2 as weights, pick a color and use it as a cluster center
        means.push(pixels[dist.sample(&mut rng)].clone());
    }

    let mut clusters: Vec<Vec<LAB>>;
    let mut iters_left = max_iter.unwrap_or(MAX_ITER);

    loop {
        // Assignment step: Clusters are formed in current iteration
        clusters = find_clusters(pixels, &pixel_chromas, &means, k);

        // Updation step: New cluster means are calculated
        let mut changed: bool = false;
        for i in 0..clusters.len() {
            let new_mean = recal_means(&clusters[i], weight);
            if means[i].distance(&new_mean) > TOLERANCE {
                changed = true;
            }

            means[i] = new_mean;
        }

        iters_left -= 1;

        if !changed || iters_left <= 0 {
            break;
        }
    }

    // The length of every cluster divided by total pixels gives the dominance of each mean
    // For every mean, the corresponding dominance is added as a tuple item
    return clusters
        .iter()
        .enumerate()
        .map(|(i, cluster)| {
            (
                means[i].clone(),
                cluster.len() as f32 / pixels.len() as f32,
            )
        })
        .collect();
}


#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
pub fn pigments(canvas: HtmlCanvasElement, k: u8, mood: Mood, batch_size: Option<u32>) -> JsValue {

    #[derive(Serialize)]
    struct PaletteColor {
        pub dominance: f32,
        pub hex: String,
        pub rgb: RGB,
        pub hsl: HSL,
    }

    // Get context from canvas element
    let ctx = canvas
        .get_context("2d")
        .unwrap()
        .unwrap()
        .dyn_into::<CanvasRenderingContext2d>()
        .unwrap();

    // Image data gathered from the canvas
    let data = ctx
        .get_image_data(0.0, 0.0, canvas.width() as f64, canvas.height() as f64)
        .unwrap()
        .data();

    // Convert to Pixels type
    let mut pixels: Pixels = (0..data.len())
        .step_by(4)
        .map(|i| LAB::from_rgb(data[i], data[i+1], data[i+2]))
        .collect();

    // Randomly choose a sample of batch size if given
    let batch = batch_size.unwrap_or(0);
    if batch != 0 && batch < canvas.width() * canvas.height() && batch > k.into() {
        let mut rng = rand::thread_rng();
        pixels = pixels
            .choose_multiple(&mut rng, batch as usize)
            .cloned()
            .collect();
    }
    
    // Generate the color palette and store it in a Vector of PaletteColor
    let weight: WeightFn = resolve_mood(&mood);
    let palettes: Vec<PaletteColor> = pigments_pixels(&pixels, k, weight, None)
        .iter()
        .map(|(color, dominance)| {
            let rgb = RGB::from(color);
            PaletteColor {
                dominance: *dominance,
                hex: rgb.hex(),
                rgb: rgb,
                hsl: HSL::from(color),
            }
        })
        .collect();

    // Convert to a JS value
    return JsValue::from_serde(&palettes).unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::{resolve_mood, Mood};

    fn cie94_f64_ref(c1: &LAB, c2: &LAB) -> f64 {
        let l1 = c1.l as f64;
        let a1 = c1.a as f64;
        let b1 = c1.b as f64;
        let l2 = c2.l as f64;
        let a2 = c2.a as f64;
        let b2 = c2.b as f64;
        let xc1 = (a1 * a1 + b1 * b1).sqrt();
        let xc2 = (a2 * a2 + b2 * b2).sqrt();
        let xdl = l2 - l1;
        let xdc = xc2 - xc1;
        let da = a1 - a2;
        let db = b1 - b2;
        let xdh_sq = (da * da + db * db) - xdc * xdc;
        let xsc = 1.0 + 0.045 * xc1;
        let xsh = 1.0 + 0.015 * xc1;
        let dc = xdc / xsc;
        let dh_sq = if xdh_sq > 0.0 { xdh_sq / (xsh * xsh) } else { 0.0 };
        (xdl * xdl + dc * dc + dh_sq).sqrt()
    }

    fn sample_colors(n: usize) -> Vec<LAB> {
        let mut out = Vec::with_capacity(n);
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..n {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D);
            out.push(LAB::from_rgb(
                (v & 0xff) as u8,
                ((v >> 8) & 0xff) as u8,
                ((v >> 16) & 0xff) as u8,
            ));
        }
        out
    }

    #[test]
    fn lab_distance_matches_f64_cie94() {
        let colors = sample_colors(128);
        let mut max_abs_err = 0.0f64;
        for c1 in &colors {
            assert_eq!(c1.distance(c1), 0.0);
            for c2 in &colors {
                let got = c1.distance(c2) as f64;
                let expected = cie94_f64_ref(c1, c2);
                let err = (got - expected).abs();
                if err > max_abs_err {
                    max_abs_err = err;
                }
            }
        }
        assert!(max_abs_err < 2e-5, "max abs err vs f64 CIE94: {}", max_abs_err);
    }

    #[test]
    fn lab_nearest_matches_distance_and_breaks_ties_first() {
        let colors = sample_colors(64);
        let palette = sample_colors(12);
        let palette_chromas: Vec<f32> = palette.iter().map(LAB::chroma).collect();
        for c in &colors {
            let (idx, d) = c.nearest(&palette);
            let (idx2, d2) = c.nearest_with_chromas(c.chroma(), &palette, &palette_chromas);
            assert_eq!(idx, idx2);
            assert_eq!(d.to_bits(), d2.to_bits());
            assert_eq!(d.to_bits(), c.distance(&palette[idx]).to_bits());
            let brute = palette
                .iter()
                .map(|m| c.distance(m))
                .enumerate()
                .min_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                .unwrap();
            assert_eq!(idx, brute.0);
            assert_eq!(d.to_bits(), brute.1.to_bits());
        }

        // Tie-breaking must pick the first minimum index
        let dup = vec![
            LAB { l: 50.0, a: 10.0, b: -10.0 },
            LAB { l: 50.0, a: 10.0, b: -10.0 },
        ];
        assert_eq!(dup[0].nearest(&dup).0, 0);
    }

    #[test]
    fn lab_nearest_never_picks_farther_finite_color() {
        // Close finite pair where f32 reciprocal multiplication inverted ordering
        let q = LAB { l: 30.730927, a: -15.304497, b: -8.473465 };
        let farther = LAB { l: 28.807014, a: 30.844604, b: -63.97438 };
        let closer = LAB { l: 79.43493, a: -15.304497, b: -8.473465 };
        assert!(cie94_f64_ref(&q, &closer) < cie94_f64_ref(&q, &farther));
        assert!(q.distance(&closer) < q.distance(&farther));
        assert_eq!(q.nearest(&vec![farther.clone(), closer.clone()]).0, 1);
        assert_eq!(q.nearest(&vec![closer.clone(), farther.clone()]).0, 0);

        // Large finite colors whose f32 squares would overflow to +inf
        let q_big = LAB { l: 6.971142e18, a: 8.99687e18, b: -4.9540536e18 };
        let c_close = LAB { l: 5.579131e18, a: -9.444549e18, b: -3.963903e18 };
        let c_far = LAB { l: -9.125408e18, a: 8.9935587e18, b: 4.6659326e18 };
        assert!(cie94_f64_ref(&q_big, &c_close) < cie94_f64_ref(&q_big, &c_far));
        assert_eq!(q_big.nearest(&vec![c_far.clone(), c_close.clone()]).0, 1);
        assert_eq!(q_big.nearest(&vec![c_close.clone(), c_far.clone()]).0, 0);

        // Tiny finite colors whose f32 squares would underflow to 0.0
        let q_tiny = LAB { l: 0.0, a: 0.0, b: 0.0 };
        let t_far = LAB { l: 2.0e-23, a: 0.0, b: 0.0 };
        let t_close = LAB { l: 1.0e-23, a: 0.0, b: 0.0 };
        assert_eq!(q_tiny.nearest(&vec![t_far, t_close]).0, 1);
    }

    /// Upstream `nearest` semantics: the first index whose public `distance` is smallest.
    fn brute_nearest(q: &LAB, palette: &[LAB]) -> (usize, f32) {
        palette
            .iter()
            .map(|c| q.distance(c))
            .enumerate()
            .min_by(|(_, a), (_, b)| a.partial_cmp(b).expect("NaN encountered"))
            .unwrap()
    }

    fn assert_nearest_matches_brute(q: &LAB, palette: &Vec<LAB>) {
        let (want_idx, want_d) = brute_nearest(q, palette);
        let (idx, d) = q.nearest(palette);
        assert_eq!(idx, want_idx, "nearest index for {}", q);
        assert_eq!(d.to_bits(), want_d.to_bits(), "nearest distance for {}", q);
        let chromas: Vec<f32> = palette.iter().map(LAB::chroma).collect();
        let (idx2, d2) = q.nearest_with_chromas(q.chroma(), palette, &chromas);
        assert_eq!(idx2, want_idx, "clustering nearest index for {}", q);
        assert_eq!(d2.to_bits(), want_d.to_bits(), "clustering nearest distance for {}", q);
    }

    #[test]
    fn lab_nearest_uses_per_candidate_precision_with_extreme_entry() {
        // One extreme entry must not switch the other candidates to a different precision
        let q = LAB { l: 0.0, a: -67.10331, b: 36.806255 };
        let palette = vec![
            LAB { l: 11.226018, a: -54.88852, b: -86.17122 },
            LAB { l: 57.679855, a: -67.10331, b: 36.806255 },
            LAB { l: 1e20, a: 0.0, b: 0.0 },
        ];
        assert!(q.distance(&palette[1]) < q.distance(&palette[0]));
        assert_nearest_matches_brute(&q, &palette);
        assert_eq!(q.nearest(&palette).0, 1);
    }

    #[test]
    fn lab_nearest_keeps_first_of_rounded_distance_ties() {
        // Distinct colors whose squared distances differ but whose f32 distances round equal
        let q = LAB { l: 0.0, a: 0.0, b: 0.0 };
        let palette = vec![
            LAB { l: 1.0, a: 0.0004, b: 0.0 },
            LAB { l: 1.0, a: 0.0, b: 0.0 },
        ];
        assert_eq!(q.distance(&palette[0]).to_bits(), q.distance(&palette[1]).to_bits());
        assert_nearest_matches_brute(&q, &palette);
        assert_eq!(q.nearest(&palette).0, 0);

        // Same tie in a palette long enough to take the large-palette loop
        let mut long = palette.clone();
        long.extend((0..30).map(|i| LAB { l: 50.0 + i as f32, a: 20.0, b: -20.0 }));
        assert_nearest_matches_brute(&q, &long);
        assert_eq!(q.nearest(&long).0, 0);
    }

    #[test]
    fn lab_nearest_matches_brute_force_on_mixed_scales() {
        let mut s = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            s.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        };
        let mut pick = |next: &mut dyn FnMut() -> u64| -> f32 {
            let v = next();
            let unit = (v >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
            match v & 7 {
                0 => unit * 1e20,
                1 => unit * 1e-20,
                2 => (unit * 4.0).round() * 0.25,
                _ => unit * 100.0,
            }
        };
        for _ in 0..20_000 {
            let q = LAB { l: pick(&mut next), a: pick(&mut next), b: pick(&mut next) };
            let n = 2 + (next() % 40) as usize;
            let palette: Vec<LAB> = (0..n)
                .map(|_| LAB { l: pick(&mut next), a: pick(&mut next), b: pick(&mut next) })
                .collect();
            assert_nearest_matches_brute(&q, &palette);
        }
    }

    #[test]
    fn lab_nearest_single_color_with_nan_returns_without_panic() {
        let query = LAB { l: f32::NAN, a: 0.0, b: 0.0 };
        let palette = vec![LAB { l: 50.0, a: 0.0, b: 0.0 }];
        let (idx, d) = query.nearest(&palette);
        assert_eq!(idx, 0);
        assert!(d.is_nan());

        let chromas = vec![palette[0].chroma()];
        let (idx2, d2) = query.nearest_with_chromas(query.chroma(), &palette, &chromas);
        assert_eq!(idx2, 0);
        assert!(d2.is_nan());
    }

    #[test]
    #[should_panic(expected = "NaN encountered")]
    fn lab_nearest_multi_color_panics_on_nan() {
        let query = LAB { l: f32::NAN, a: 0.0, b: 0.0 };
        let palette = vec![
            LAB { l: 50.0, a: 0.0, b: 0.0 },
            LAB { l: 60.0, a: 0.0, b: 0.0 },
        ];
        let _ = query.nearest(&palette);
    }

    #[test]
    fn pigments_pixels_end_to_end_and_uniform_fallback() {
        let w = resolve_mood(&Mood::Dominant);
        let pixels = sample_colors(500);
        let pal = pigments_pixels(&pixels, 5, w, Some(15));
        assert_eq!(pal.len(), 5);
        let dom_sum: f32 = pal.iter().map(|(_, d)| *d).sum();
        assert!((dom_sum - 1.0).abs() < 1e-3, "dom_sum={}", dom_sum);
        for (c, _) in &pal {
            assert!(c.l.is_finite() && c.a.is_finite() && c.b.is_finite());
        }

        // Uniform color triggers WeightedIndex fallback
        let same = vec![LAB::from_rgb(120, 80, 200); 50];
        let pal_same = pigments_pixels(&same, 4, w, Some(10));
        assert_eq!(pal_same.len(), 1);
        assert!((pal_same[0].1 - 1.0).abs() < 1e-3);
    }
}
