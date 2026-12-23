package bpe

import (
	"cmp"
	"container/heap"
	"fmt"
	"slices"

	"github.com/thirathawat/bpe-tokenizer/internal/split"
)

// Train returns a vocabulary with up to size tokens, which it learns from text. The first 256
// are the single bytes, in order. Each token after them joins the two neighbors that occur
// together most often in the text, as the tokens before it encode it. On a tie, the token that
// sorts first wins. The vocabulary is smaller than size if no neighbors are left to join. Train
// returns an error if size is less than [MinSize].
func Train(text string, size int) (*Vocabulary, error) {
	if size < MinSize {
		return nil, fmt.Errorf("size %d is less than %d", size, MinSize)
	}
	vocabulary := &Vocabulary{ids: make(map[string]int, MinSize)}
	for b := range MinSize {
		vocabulary.add(string([]byte{byte(b)}))
	}

	pairs := newPairCounts(text)
	for len(vocabulary.tokens) < size {
		token, ok := pairs.mostFrequent()
		if !ok {
			break
		}
		vocabulary.add(token)
		pairs.join(token, vocabulary.ids)
	}
	return vocabulary, nil
}

// pairCounts counts the tokens that neighbors in a text can form.
type pairCounts struct {
	// pieces holds the distinct pieces of the text.
	pieces []countedPiece
	// pairs holds the pairs of neighbors by the token that they form.
	pairs map[string]*pair
	// queue holds every pair with its current count, and some with earlier counts. Without it,
	// each new token needs a scan of all pairs, which took over 20 times as long for a vocabulary
	// of GPT-2's size.
	queue pairQueue
}

// countedPiece is a piece that occurs count times in the text.
type countedPiece struct {
	parts parts
	count int
}

// pair describes neighbors that form the same token.
type pair struct {
	count int
	// pieces holds the index of each piece that has the pair. It can also hold pieces that had
	// it earlier, and duplicates.
	pieces []int
}

func newPairCounts(text string) *pairCounts {
	counts := make(map[string]int)
	for piece := range split.Pieces(text) {
		counts[piece]++
	}

	p := &pairCounts{pairs: make(map[string]*pair)}
	textChanges := make(map[string]int)
	for piece, count := range counts {
		parts := newParts(piece)
		p.pieces = append(p.pieces, countedPiece{parts: parts, count: count})
		pieceChanges := make(map[string]int)
		for formed := range parts.pairs() {
			pieceChanges[formed]++
		}
		p.recordChanges(len(p.pieces)-1, pieceChanges, textChanges)
	}
	p.apply(textChanges)
	return p
}

// mostFrequent returns the token that neighbors form most often. It reports false if there are
// no neighbors.
func (p *pairCounts) mostFrequent() (string, bool) {
	for len(p.queue) > 0 {
		first := p.queue[0]
		if pair, ok := p.pairs[first.token]; ok && pair.count == first.count {
			return first.token, true
		}
		heap.Pop(&p.queue)
	}
	return "", false
}

// join updates the counts after token was added to ids.
func (p *pairCounts) join(token string, ids map[string]int) {
	textChanges := make(map[string]int)
	pieces := p.pairs[token].pieces
	slices.Sort(pieces)
	for _, i := range slices.Compact(pieces) {
		pieceChanges := make(map[string]int)
		for formed := range p.pieces[i].parts.pairs() {
			pieceChanges[formed]--
		}
		p.pieces[i].parts.join(ids)
		for formed := range p.pieces[i].parts.pairs() {
			pieceChanges[formed]++
		}
		p.recordChanges(i, pieceChanges, textChanges)
	}
	p.apply(textChanges)
}

// recordChanges adds the piece with index i to each pair that it gained, and adds the effect on
// the whole text to textChanges. pieceChanges holds how many more or fewer times the piece has
// each pair, by the token that the pair forms.
func (p *pairCounts) recordChanges(i int, pieceChanges, textChanges map[string]int) {
	for formed, change := range pieceChanges {
		textChanges[formed] += change * p.pieces[i].count
		if change > 0 {
			if p.pairs[formed] == nil {
				p.pairs[formed] = &pair{}
			}
			p.pairs[formed].pieces = append(p.pairs[formed].pieces, i)
		}
	}
}

// apply adds textChanges to the counts. It queues each pair with a new count, and removes the
// pairs that are no longer in the text.
func (p *pairCounts) apply(textChanges map[string]int) {
	for formed, change := range textChanges {
		if change == 0 {
			continue
		}
		pair := p.pairs[formed]
		pair.count += change
		if pair.count == 0 {
			delete(p.pairs, formed)
			continue
		}
		heap.Push(&p.queue, countedToken{token: formed, count: pair.count})
	}
}

// countedToken is a token that neighbors formed count times.
type countedToken struct {
	token string
	count int
}

// pairQueue is a heap of tokens, with the most frequent one first.
type pairQueue []countedToken

func (q *pairQueue) Len() int { return len(*q) }

func (q *pairQueue) Less(i, j int) bool {
	a, b := (*q)[i], (*q)[j]
	return cmp.Or(cmp.Compare(b.count, a.count), cmp.Compare(a.token, b.token)) < 0
}

func (q *pairQueue) Swap(i, j int) { (*q)[i], (*q)[j] = (*q)[j], (*q)[i] }

// Push implements [heap.Interface].
func (q *pairQueue) Push(next any) { *q = append(*q, next.(countedToken)) }

// Pop implements [heap.Interface].
func (q *pairQueue) Pop() any {
	last := len(*q) - 1
	next := (*q)[last]
	*q = (*q)[:last]
	return next
}
