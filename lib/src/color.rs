use std::{convert::From, fmt};
use serde_derive::Serialize;

#[derive(Serialize, Clone)]
pub struct RGB {
    pub r: u8,
    pub g: u8,
    pub b: u8
}

#[derive(Clone)]
pub struct LAB {
    pub l: f32,
    pub a: f32,
    pub b: f32
}

#[derive(Serialize, Clone)]
pub struct HSL {
    pub h: f32,
    pub s: f32,
    pub l: f32
}

// RGB -> XYZ -> LAB conversions and vice versa from https://www.easyrgb.com/en/math.php
// Continuity correction of the function from http://www.brucelindbloom.com/index.html?LContinuity.html
const KAPPA: f32 = 24389.0 / 27.0;
const EPSILON: f32 = 216.0 / 24389.0;
const EPSILON_CUBE_ROOT: f32 = 0.20689655172413796;

fn map_rgb_xyz(val: f32) -> f32 {
    return (val / 255.0).powf(2.19921875) * 100.0;
}

fn map_xyz_rgb(val: f32) -> u8 {
    (val.powf(1.0 / 2.19921875) * 255.0) as u8
}


fn map_xyz_lab(val: f32) -> f32 {
    if val > EPSILON {
        return val.powf(1.0 / 3.0);
    } else {
        return (KAPPA * val + 16.0) / 116.0;
    }
}

impl RGB {
    /**
     * Converts the color to the corresponding hex color code
     */
    pub fn hex(&self) -> String {
        return str::replace(
            &format!("#{:2X}{:2X}{:2X}", self.r, self.g, self.b),
            " ",
            "0",
        );
    }

    /**
     * Converts the color to the corresponding XYZ color space
     */
    pub fn to_xyz(&self) -> (f32, f32, f32) {
        let var_r = map_rgb_xyz(self.r.into());
        let var_g = map_rgb_xyz(self.g.into());
        let var_b = map_rgb_xyz(self.b.into());

        return (
            var_r*0.57667 + var_g*0.18555 + var_b*0.18819,
            var_r*0.29738 + var_g*0.62735 + var_b*0.07527,
            var_r*0.02703 + var_g*0.07069 + var_b*0.99110
        );
    }
}

impl From<&LAB> for RGB {

    /**
     * Creates equivalent RGB color from LAB color
     */
    fn from(color: &LAB) -> Self {
        let xyz = color.to_xyz();
        let var_x = xyz.0 / 100.0;
        let var_y = xyz.1 / 100.0;
        let var_z = xyz.2 / 100.0;
        
        return RGB {
            r: map_xyz_rgb(var_x*2.04137 + var_y*-0.56495 + var_z*-0.34469),
            g: map_xyz_rgb(var_x*-0.96927 + var_y*1.87601 + var_z*0.04156),
            b: map_xyz_rgb(var_x*0.01345 + var_y*-0.11839 + var_z*1.01541)
        };
    }
}

fn hue_to_rgb(v1: f32, v2: f32, mut vh: f32) -> f32 {
    if vh < 0.0 {
        vh += 1.0;
    }
    if vh > 1.0 {
        vh -= 1.0;
    }

    if 6.0 * vh < 1.0 {
        return v1 + ( v2 - v1 ) * 6.0 * vh;
    }
    if 2.0 * vh < 1.0 {
        return v2;
    }
    if 3.0 * vh < 2.0 {
        return v1 + ( v2 - v1 ) * ( ( 2.0 / 3.0 ) - vh ) * 6.0;
    }

    return v1;
}

impl From<&HSL> for RGB {
    fn from(color: &HSL) -> Self {
        let mut rgb_color = RGB {
            r: (color.l * 255.0) as u8,
            g: (color.l * 255.0) as u8,
            b: (color.l * 255.0) as u8
        };

        if color.s != 0.0 {
            let var_2 = if color.l < 0.5 {
                color.l * (1.0 + color.s)
            } else {
                (color.l + color.s) - (color.s * color.l)
            };

            let var_1 = 2.0 * color.l - var_2;

            rgb_color.r = (255.0 * hue_to_rgb(var_1, var_2, color.h + 1.0/3.0)) as u8;
            rgb_color.g = (255.0 * hue_to_rgb(var_1, var_2, color.h)) as u8;
            rgb_color.b = (255.0 * hue_to_rgb(var_1, var_2, color.h - ( 1.0 / 3.0 ) )) as u8;
        }

        return rgb_color;
    }
}


impl LAB {

    /**
     * Helper function to create a LAB color from RGB values without creating intermediate struct
     */
    pub fn from_rgb(r: u8, g: u8, b: u8) -> Self {
        Self::from(&RGB {
            r: r,
            g: g,
            b: b,
        })
    }

    /**
     * Calculates the chroma of the color 
     */
    #[inline]
    pub fn chroma(&self) -> f32 {
        (self.a * self.a + self.b * self.b).sqrt()
    }

    /// Chroma in `f64` used by the fallback path for extreme/subnormal `f32` inputs.
    #[inline]
    fn chroma_f64(&self) -> f64 {
        let a = self.a as f64;
        let b = self.b as f64;
        (a * a + b * b).sqrt()
    }

    /// Squared Delta E(1994) in `f32` using exact division to stay consistent with `distance`.
    #[inline]
    pub(crate) fn distance_sq_f32(
        &self,
        xc1: f32,
        xsc: f32,
        xsh_sq: f32,
        color: &LAB,
        xc2: f32,
    ) -> f32 {
        let xdl = color.l - self.l;
        let xda = self.a - color.a;
        let xdb = self.b - color.b;
        let xdc = xc2 - xc1;
        let xdh_sq = (xda * xda + xdb * xdb) - xdc * xdc;
        let dc_scaled = xdc / xsc;
        let dh_sq_scaled = if xdh_sq > 0.0 {
            xdh_sq / xsh_sq
        } else {
            0.0
        };
        xdl * xdl + dc_scaled * dc_scaled + dh_sq_scaled
    }

    /// Squared Delta E(1994) in `f64` so finite `f32` inputs never overflow or underflow.
    #[inline]
    pub(crate) fn distance_sq_f64(
        &self,
        xc1: f64,
        xsc: f64,
        xsh_sq: f64,
        color: &LAB,
        xc2: f64,
    ) -> f64 {
        let xdl = color.l as f64 - self.l as f64;
        let xda = self.a as f64 - color.a as f64;
        let xdb = self.b as f64 - color.b as f64;
        let xdc = xc2 - xc1;
        let xdh_sq = (xda * xda + xdb * xdb) - xdc * xdc;
        let dc_scaled = xdc / xsc;
        let dh_sq_scaled = if xdh_sq > 0.0 {
            xdh_sq / xsh_sq
        } else {
            0.0
        };
        xdl * xdl + dc_scaled * dc_scaled + dh_sq_scaled
    }

    /// Exact `f64` nearest-color search used when `f32` intermediates hit overflow,
    /// underflow, subnormals, or NaN.
    #[cold]
    #[inline(never)]
    fn nearest_f64(&self, colors: &[LAB]) -> (usize, f64) {
        let xc1 = self.chroma_f64();
        let xsc = 1.0 + 0.045 * xc1;
        let xsh = 1.0 + 0.015 * xc1;
        let xsh_sq = xsh * xsh;

        let mut best_idx = 0usize;
        let mut best_d2 =
            self.distance_sq_f64(xc1, xsc, xsh_sq, &colors[0], colors[0].chroma_f64());
        for (idx, c) in colors.iter().enumerate().skip(1) {
            let d2 = self.distance_sq_f64(xc1, xsc, xsh_sq, c, c.chroma_f64());
            if d2.partial_cmp(&best_d2).expect("NaN encountered") == std::cmp::Ordering::Less {
                best_d2 = d2;
                best_idx = idx;
            }
        }
        (best_idx, best_d2)
    }

    /// Returns squared Delta E(1994) as `f64`, using the `f32` fast path for normal
    /// values and falling back to `f64` on overflow/underflow/subnormal/NaN.
    #[inline]
    pub(crate) fn distance_sq_checked(
        &self,
        xc1: f32,
        xsc: f32,
        xsh_sq: f32,
        color: &LAB,
        xc2: f32,
    ) -> f64 {
        let d2 = self.distance_sq_f32(xc1, xsc, xsh_sq, color, xc2);
        if d2.is_normal() || (d2 == 0.0 && *self == *color) {
            d2 as f64
        } else {
            let xc1_64 = self.chroma_f64();
            let xsc_64 = 1.0 + 0.045 * xc1_64;
            let xsh_64 = 1.0 + 0.015 * xc1_64;
            self.distance_sq_f64(xc1_64, xsc_64, xsh_64 * xsh_64, color, color.chroma_f64())
        }
    }

    /// Finds the index and squared Delta E(1994) to the nearest color using
    /// precomputed `f32` chromas for both `self` and `colors`.
    #[inline]
    pub(crate) fn nearest_sq_with_chromas(
        &self,
        xc1: f32,
        colors: &[LAB],
        chromas: &[f32],
    ) -> (usize, f64) {
        assert!(!colors.is_empty() && colors.len() == chromas.len());
        let xsc = 1.0 + 0.045 * xc1;
        let xsh = 1.0 + 0.015 * xc1;
        let xsh_sq = xsh * xsh;

        let mut best_idx = 0usize;
        let mut best_d2 = self.distance_sq_f32(xc1, xsc, xsh_sq, &colors[0], chromas[0]);
        if !best_d2.is_normal() && !(best_d2 == 0.0 && *self == colors[0]) {
            return self.nearest_f64(colors);
        }
        for idx in 1..colors.len() {
            let c = &colors[idx];
            let d2 = self.distance_sq_f32(xc1, xsc, xsh_sq, c, chromas[idx]);
            if !d2.is_normal() && !(d2 == 0.0 && *self == *c) {
                return self.nearest_f64(colors);
            }
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = idx;
            }
        }
        (best_idx, best_d2 as f64)
    }

    /**
     * Finds the index and distance from nearest color from a group of colors
     */
    pub fn nearest(&self, colors: &Vec<LAB>) -> (usize, f32) {
        assert!(!colors.is_empty());
        let xc1 = self.chroma();
        let xsc = 1.0 + 0.045 * xc1;
        let xsh = 1.0 + 0.015 * xc1;
        let xsh_sq = xsh * xsh;

        let mut best_idx = 0usize;
        let mut best_d2 = self.distance_sq_f32(xc1, xsc, xsh_sq, &colors[0], colors[0].chroma());
        if !best_d2.is_normal() && !(best_d2 == 0.0 && *self == colors[0]) {
            let (idx, d2) = self.nearest_f64(colors);
            return (idx, d2.sqrt() as f32);
        }
        for (idx, c) in colors.iter().enumerate().skip(1) {
            let d2 = self.distance_sq_f32(xc1, xsc, xsh_sq, c, c.chroma());
            if !d2.is_normal() && !(d2 == 0.0 && *self == *c) {
                let (idx, d2) = self.nearest_f64(colors);
                return (idx, d2.sqrt() as f32);
            }
            if d2 < best_d2 {
                best_d2 = d2;
                best_idx = idx;
            }
        }
        (best_idx, best_d2.sqrt())
    }

    /**
     * Calculates Delta E(1994) between two colors
     */
    pub fn distance(&self, color: &LAB) -> f32 {
        let xc1 = self.chroma();
        let xsc = 1.0 + 0.045 * xc1;
        let xsh = 1.0 + 0.015 * xc1;
        let d2 = self.distance_sq_f32(xc1, xsc, xsh * xsh, color, color.chroma());
        if d2.is_normal() || (d2 == 0.0 && *self == *color) {
            d2.sqrt()
        } else {
            let xc1_64 = self.chroma_f64();
            let xsc_64 = 1.0 + 0.045 * xc1_64;
            let xsh_64 = 1.0 + 0.015 * xc1_64;
            self.distance_sq_f64(xc1_64, xsc_64, xsh_64 * xsh_64, color, color.chroma_f64())
                .sqrt() as f32
        }
    }

    pub fn to_xyz(&self) -> (f32, f32, f32) {
        let mut var_y = (self.l + 16.0) / 116.0;
        let mut var_x = self.a / 500.0 + var_y;
        let mut var_z = var_y - self.b / 200.0;

        if var_x > EPSILON_CUBE_ROOT {
            var_x = var_x.powi(3);
        } else {
            var_x = ((var_x * 116.0) - 16.0) / KAPPA;
        }
        if self.l > EPSILON * KAPPA {
            var_y = var_y.powi(3);
        } else {
            var_y = self.l / KAPPA;
        }
        if var_z > EPSILON_CUBE_ROOT {
            var_z = var_z.powi(3);
        } else {
            var_z = ((var_z * 116.0) - 16.0) / KAPPA;
        }

        return (var_x * 95.047, var_y * 100.0, var_z * 108.883);
    }

}

impl From<&RGB> for LAB {

    /**
     * Creates equivalent LAB color from RGB color
     */
    fn from(color: &RGB) -> Self {
        let xyz = color.to_xyz();

        let var_x = map_xyz_lab(xyz.0 / 95.047);
        let var_y = map_xyz_lab(xyz.1 / 100.0);
        let var_z = map_xyz_lab(xyz.2 / 108.883);

        return LAB {
            l: 116.0 * var_y - 16.0,
            a: 500.0 * (var_x - var_y),
            b: 200.0 * (var_y - var_z)
        };
    }
}

impl From<&RGB> for HSL {
    fn from(color: &RGB) -> Self {
        let var_r = color.r as f32 / 255.0;
        let var_g = color.g as f32 / 255.0;
        let var_b = color.b as f32 / 255.0;

        let var_max = var_r.max(var_g.max(var_b));
        let var_min = var_r.min(var_g.min(var_b));
        let del_max = var_max - var_min;

        let mut hsl_color = HSL {
            h: 0.0,
            s: 0.0,
            l: (var_max + var_min) / 2.0
        };

        if del_max != 0.0 {
            hsl_color.s = if hsl_color.l < 0.5 {
                del_max / (var_max + var_min)
            } else {
                del_max / (2.0 - var_max - var_min)
            };

            let del_r = (((var_max - var_r) / 6.0) + del_max / 2.0) / del_max;
            let del_g = (((var_max - var_g) / 6.0) + del_max / 2.0) / del_max;
            let del_b = (((var_max - var_b) / 6.0) + del_max / 2.0) / del_max;

            hsl_color.h = if var_r == var_max {
                del_b - del_g
            } else if var_g == var_max {
                1.0 / 3.0 + del_r - del_b
            } else if var_b == var_max {
                2.0 / 3.0 + del_g - del_r
            } else {
                hsl_color.h
            };

            if hsl_color.h < 0.0 {
                hsl_color.h += 1.0;
            } else if hsl_color.h > 1.0 {
                hsl_color.h -= 1.0;
            }
        }

        return hsl_color;
    }
}

impl From<&LAB> for HSL {
    fn from(color: &LAB) -> Self {
        return HSL::from(&RGB::from(color));
    }
}

impl PartialEq for LAB {
    fn eq(&self, other: &Self) -> bool {
        return !(self.l != other.l || self.a != other.a || self.b != other.b);
    }
}

impl PartialEq for RGB {
    fn eq(&self, other: &Self) -> bool {
        return !(self.r != other.r || self.g != other.g || self.b != other.b);
    }
}

impl fmt::Display for LAB {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "lab({}, {}, {})", self.l, self.a, self.b)
    }
}

impl fmt::Display for HSL {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hsl({}, {}%, {}%)", self.h * 360.0, self.s * 100.0, self.l * 100.0)
    }
}

impl fmt::Display for RGB {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rgb({}, {}, {})", self.r, self.g, self.b)
    }
}