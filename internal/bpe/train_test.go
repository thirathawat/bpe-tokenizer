package bpe

import (
	"maps"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/thirathawat/bpe-tokenizer/internal/split"
)

func TestTrain(t *testing.T) {
	tests := []struct {
		name string
		text string
		size int
		want []string
	}{
		{"only bytes", "aaaa", 256, nil},
		{"most frequent first", "xyxy abab ab", 257, []string{"ab"}},
		{"joins learned tokens", "abc\nabc\nabc\nab", 258, []string{"ab", "abc"}},
		{"smallest bytes on a tie", "dc ba", 257, []string{" b"}},
		{"not across pieces", "a1a1a1", 300, nil},
		{"stops when all pieces are tokens", "abc", 300, []string{"ab", "abc"}},
		{"empty text", "", 300, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			vocabulary, err := Train(tt.text, tt.size)
			if err != nil {
				t.Fatal(err)
			}
			if got := vocabulary.Tokens(); !slices.Equal(got, withBytes(tt.want...)) {
				t.Errorf("Train(%q, %d) learned %q, want %q", tt.text, tt.size, got[256:], tt.want)
			}
		})
	}
}

func TestTrainRejectsSizeWithoutRoomForBytes(t *testing.T) {
	if _, err := Train("text", 255); err == nil {
		t.Error("Train with size 255 succeeded, want an error")
	}
}

// Learned tokens can overlap in ways that change how earlier ones join, so this compares
// training with a version that encodes the whole text again for every token.
func TestTrainMatchesCountingFromScratch(t *testing.T) {
	random := rand.New(rand.NewPCG(1, 2))
	for range 300 {
		var text strings.Builder
		for range 1 + random.IntN(120) {
			text.WriteByte("aaabbc  1"[random.IntN(9)])
		}
		vocabulary, err := Train(text.String(), 290)
		if err != nil {
			t.Fatal(err)
		}
		if got, want := vocabulary.Tokens(), trainFromScratch(text.String(), 290); !slices.Equal(got, want) {
			t.Errorf("Train(%q, 290) learned %q, want %q", text.String(), got[256:], want[256:])
		}
	}
}

// Training must not need more memory for every token that it learns from a long piece.
func TestJoinKeepsOnlyChangedPairs(t *testing.T) {
	// Two pieces, so that an index of one can't hide a repeated index of the other.
	pairs := newPairCounts("ababxyxyxyxy\nababxyxyxyxyx")
	vocabulary := newVocabulary(t, "ab")
	queued := len(pairs.queue)
	pairs.join("ab", vocabulary.ids)

	for _, token := range []string{"xy", "yx"} {
		if got := len(pairs.pairs[token].pieces); got != 2 {
			t.Errorf("%q has %d piece indexes, want 2", token, got)
		}
	}
	// The new pairs form "abab" and "abx". No "ab", "ba" or "bx" is left to queue.
	if got := len(pairs.queue) - queued; got != 2 {
		t.Errorf("join queued %d tokens, want 2", got)
	}
}

func trainFromScratch(text string, size int) []string {
	tokens := withBytes()
	for len(tokens) < size {
		counts := make(map[string]int)
		for piece := range split.Pieces(text) {
			ids := encodeByScanning(tokens, piece)
			for i := 1; i < len(ids); i++ {
				counts[tokens[ids[i-1]]+tokens[ids[i]]]++
			}
		}
		if len(counts) == 0 {
			break
		}
		best := slices.MinFunc(slices.Sorted(maps.Keys(counts)), func(a, b string) int {
			return counts[b] - counts[a]
		})
		tokens = append(tokens, best)
	}
	return tokens
}
