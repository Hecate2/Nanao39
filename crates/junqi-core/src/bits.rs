//! A small fixed-size bitset. The four-country board has 129 nodes, so three
//! 64-bit words are needed.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Bits(pub [u64; 3]);

impl Bits {
    pub const EMPTY: Bits = Bits([0; 3]);

    #[inline]
    pub fn set(&mut self, i: usize) {
        self.0[i >> 6] |= 1u64 << (i & 63);
    }

    #[inline]
    pub fn clear(&mut self, i: usize) {
        self.0[i >> 6] &= !(1u64 << (i & 63));
    }

    #[inline]
    pub fn get(&self, i: usize) -> bool {
        (self.0[i >> 6] >> (i & 63)) & 1 != 0
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0 == [0, 0, 0]
    }

    #[inline]
    pub fn count(&self) -> u32 {
        self.0[0].count_ones() + self.0[1].count_ones() + self.0[2].count_ones()
    }

    #[inline]
    pub fn or(self, o: Bits) -> Bits {
        Bits([
            self.0[0] | o.0[0],
            self.0[1] | o.0[1],
            self.0[2] | o.0[2],
        ])
    }

    #[inline]
    pub fn and(self, o: Bits) -> Bits {
        Bits([
            self.0[0] & o.0[0],
            self.0[1] & o.0[1],
            self.0[2] & o.0[2],
        ])
    }

    #[inline]
    pub fn and_not(self, o: Bits) -> Bits {
        Bits([
            self.0[0] & !o.0[0],
            self.0[1] & !o.0[1],
            self.0[2] & !o.0[2],
        ])
    }

    pub fn iter(&self) -> BitsIter {
        BitsIter { b: *self, w: 0 }
    }
}

pub struct BitsIter {
    b: Bits,
    w: usize,
}

impl Iterator for BitsIter {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        while self.w < 3 {
            let word = self.b.0[self.w];
            if word == 0 {
                self.w += 1;
                continue;
            }
            let bit = word.trailing_zeros() as usize;
            self.b.0[self.w] = word & (word - 1);
            return Some(self.w * 64 + bit);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_get_iter() {
        let mut b = Bits::EMPTY;
        b.set(0);
        b.set(64);
        b.set(128);
        assert!(b.get(0) && b.get(64) && b.get(128));
        assert_eq!(b.count(), 3);
        let v: Vec<usize> = b.iter().collect();
        assert_eq!(v, vec![0, 64, 128]);
        b.clear(64);
        assert!(!b.get(64));
    }
}
