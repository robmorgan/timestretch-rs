//! Fixed-capacity ring buffer for real-time audio paths.

/// Fixed-capacity ring buffer.
///
/// The buffer never allocates after construction and never shifts memory.
/// All operations are O(n) in the number of elements copied, with deterministic
/// upper bounds.
#[derive(Debug, Clone)]
pub struct RingBuffer<T>
where
    T: Copy + Default,
{
    data: Vec<T>,
    head: usize,
    tail: usize,
    len: usize,
}

impl<T> RingBuffer<T>
where
    T: Copy + Default,
{
    /// Creates a ring buffer with fixed capacity.
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            data: vec![T::default(); cap],
            head: 0,
            tail: 0,
            len: 0,
        }
    }

    /// Returns the number of elements currently stored.
    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Returns the fixed capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    /// Returns available free space.
    #[inline]
    pub fn available(&self) -> usize {
        self.capacity().saturating_sub(self.len)
    }

    /// Clears the ring buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.head = 0;
        self.tail = 0;
        self.len = 0;
    }

    /// Pushes one element. Returns `false` if the buffer is full.
    #[inline]
    pub fn push(&mut self, value: T) -> bool {
        if self.len == self.capacity() || self.capacity() == 0 {
            return false;
        }
        self.data[self.tail] = value;
        self.tail = (self.tail + 1) % self.capacity();
        self.len += 1;
        true
    }

    /// Pops one element from the front.
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 || self.capacity() == 0 {
            return None;
        }
        let value = self.data[self.head];
        self.head = (self.head + 1) % self.capacity();
        self.len -= 1;
        if self.len == 0 {
            self.head = 0;
            self.tail = 0;
        }
        Some(value)
    }

    /// Pushes as many items as fit from `input`.
    ///
    /// Returns the number of items pushed.
    pub fn push_slice(&mut self, input: &[T]) -> usize {
        if input.is_empty() || self.capacity() == 0 || self.available() == 0 {
            return 0;
        }
        let to_push = input.len().min(self.available());
        let first = to_push.min(self.capacity() - self.tail);
        self.data[self.tail..self.tail + first].copy_from_slice(&input[..first]);
        self.tail = (self.tail + first) % self.capacity();

        let second = to_push - first;
        if second > 0 {
            self.data[..second].copy_from_slice(&input[first..first + second]);
            self.tail = second;
        }

        self.len += to_push;
        to_push
    }

    /// Pops as many items as available into `output`.
    ///
    /// Returns the number of items popped.
    pub fn pop_slice(&mut self, output: &mut [T]) -> usize {
        let count = self.peek_slice(0, output);
        self.discard(count);
        count
    }

    /// Read without consuming, starting `offset` elements from the front.
    pub fn peek_slice(&self, offset: usize, output: &mut [T]) -> usize {
        let count = output.len().min(self.len.saturating_sub(offset));
        if count == 0 {
            return 0;
        }
        let start = (self.head + offset) % self.capacity();
        let first = count.min(self.capacity() - start);
        output[..first].copy_from_slice(&self.data[start..start + first]);
        output[first..count].copy_from_slice(&self.data[..count - first]);
        count
    }

    /// Release a previously inspected prefix.
    pub fn discard(&mut self, count: usize) {
        assert!(count <= self.len);
        if count == self.len {
            self.clear();
        } else {
            self.head = (self.head + count) % self.capacity();
            self.len -= count;
        }
    }
}

impl<T: Copy + Default + timestretch_core::memory::HeapBytes> timestretch_core::memory::HeapBytes
    for RingBuffer<T>
{
    fn heap_bytes(&self) -> usize {
        self.data.heap_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::RingBuffer;

    #[test]
    fn push_pop_wrap() {
        let mut rb = RingBuffer::<i32>::with_capacity(4);
        assert_eq!(rb.push_slice(&[1, 2, 3]), 3);
        let mut out = [0; 2];
        assert_eq!(rb.pop_slice(&mut out), 2);
        assert_eq!(out, [1, 2]);
        assert_eq!(rb.push_slice(&[4, 5, 6]), 3);
        let mut peek = [0; 3];
        assert_eq!(rb.peek_slice(1, &mut peek), 3);
        assert_eq!(peek, [4, 5, 6]);
        assert_eq!(rb.len(), 4);
        let mut out2 = [0; 4];
        assert_eq!(rb.pop_slice(&mut out2), 4);
        assert_eq!(out2, [3, 4, 5, 6]);
    }

    #[test]
    fn bounded_capacity() {
        let mut rb = RingBuffer::<f32>::with_capacity(2);
        assert_eq!(rb.push_slice(&[1.0, 2.0, 3.0]), 2);
        assert_eq!(rb.len(), 2);
        assert_eq!(rb.available(), 0);
    }
}
