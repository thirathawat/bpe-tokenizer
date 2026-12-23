package bpe

import (
	"cmp"
	"container/heap"
	"iter"
)

// parts is a piece of text cut into tokens.
type parts struct {
	piece string
	// ends holds the offset after each token, by the offset that the token starts at. It's 0 at
	// the other offsets.
	ends []int
}

// newParts cuts piece into single bytes.
func newParts(piece string) parts {
	ends := make([]int, len(piece))
	for start := range ends {
		ends[start] = start + 1
	}
	return parts{piece: piece, ends: ends}
}

// join joins neighbors that form a token in ids until none do. The token with the lowest ID
// comes first, and the leftmost one if it occurs more than once.
func (p parts) join(ids map[string]int) {
	// previous holds the offset of the token before each token, or -1 for the first.
	previous := make([]int, len(p.piece))
	var queue candidateQueue
	addCandidate := func(start int) {
		if start < 0 || p.ends[start] == len(p.piece) {
			return
		}
		end := p.ends[p.ends[start]]
		if id, ok := ids[p.piece[start:end]]; ok {
			heap.Push(&queue, candidate{id: id, start: start, end: end})
		}
	}
	before := -1
	for start := 0; start < len(p.piece); start = p.ends[start] {
		previous[start] = before
		before = start
		addCandidate(start)
	}

	for len(queue) > 0 {
		next := heap.Pop(&queue).(candidate)
		middle := p.ends[next.start]
		// An earlier join can have changed the tokens that this candidate is about.
		if middle == 0 || middle == len(p.piece) || p.ends[middle] != next.end {
			continue
		}
		p.ends[next.start], p.ends[middle] = next.end, 0
		if next.end < len(p.piece) {
			previous[next.end] = next.start
		}
		addCandidate(previous[next.start])
		addCandidate(next.start)
	}
}

// tokens returns the tokens in order.
func (p parts) tokens() iter.Seq[string] {
	return func(yield func(string) bool) {
		for start := 0; start < len(p.piece); start = p.ends[start] {
			if !yield(p.piece[start:p.ends[start]]) {
				return
			}
		}
	}
}

// pairs returns the token that each two neighbors would form, in order.
func (p parts) pairs() iter.Seq[string] {
	return func(yield func(string) bool) {
		for start := 0; start < len(p.piece) && p.ends[start] < len(p.piece); start = p.ends[start] {
			if !yield(p.piece[start:p.ends[p.ends[start]]]) {
				return
			}
		}
	}
}

// candidate is a token that two neighbors in a piece can form.
type candidate struct {
	id, start, end int
}

// candidateQueue is a heap of candidates in the order to join them.
type candidateQueue []candidate

func (q *candidateQueue) Len() int { return len(*q) }

func (q *candidateQueue) Less(i, j int) bool {
	a, b := (*q)[i], (*q)[j]
	return cmp.Or(cmp.Compare(a.id, b.id), cmp.Compare(a.start, b.start)) < 0
}

func (q *candidateQueue) Swap(i, j int) { (*q)[i], (*q)[j] = (*q)[j], (*q)[i] }

// Push implements [heap.Interface].
func (q *candidateQueue) Push(next any) { *q = append(*q, next.(candidate)) }

// Pop implements [heap.Interface].
func (q *candidateQueue) Pop() any {
	last := len(*q) - 1
	next := (*q)[last]
	*q = (*q)[:last]
	return next
}
