package vocabfile

import (
	"slices"
	"strings"
	"testing"
)

func TestFormat(t *testing.T) {
	tests := []struct {
		name   string
		tokens []string
		want   string
	}{
		{"nothing", nil, ""},
		{"tokens", []string{"h", "\xff", " the"}, "aA== 0\n/w== 1\nIHRoZQ== 2\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := string(Format(tt.tokens)); got != tt.want {
				t.Errorf("Format(%q) = %q, want %q", tt.tokens, got, tt.want)
			}
		})
	}
}

func TestParse(t *testing.T) {
	want := []string{"h", "\xff", " the"}
	for _, data := range []string{
		"aA== 0\n/w== 1\nIHRoZQ== 2\n",
		"aA== 0\n/w== 1\nIHRoZQ== 2",
	} {
		if got, err := Parse([]byte(data)); err != nil || !slices.Equal(got, want) {
			t.Errorf("Parse(%q) = %q, %v, want %q", data, got, err, want)
		}
	}
}

func TestParseNamesLineWithError(t *testing.T) {
	_, err := Parse([]byte("aA== 0\naQ== 1\nag== 3\nqQ== 4\n"))
	if err == nil || !strings.Contains(err.Error(), "line 3") {
		t.Errorf("Parse error = %v, want one about line 3", err)
	}
}

func TestParseRejects(t *testing.T) {
	tests := []struct {
		name string
		data string
	}{
		{"line without ID", "aA== 0\naQ==\n"},
		{"token that isn't base64", "aA== 0\na! 1\n"},
		{"ID that isn't a number", "aA== 0\naQ== one\n"},
		{"token with unused bits set", "aB== 0\n"},
		{"carriage return in a token", "a\rA== 0\n"},
		{"carriage return in an ID", "aA== 0\r\n"},
		{"skipped ID", "aA== 0\naQ== 2\n"},
		{"repeated ID", "aA== 0\naQ== 0\n"},
		{"cut-off ID", "aA== 0\naQ== "},
		{"empty line", "aA== 0\n\naQ== 1\n"},
		{"another format", `{"h": 0}`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got, err := Parse([]byte(tt.data)); err == nil {
				t.Errorf("Parse(%q) = %q, want an error", tt.data, got)
			}
		})
	}
}

func TestParseLongToken(t *testing.T) {
	tokens := []string{strings.Repeat("a", 1<<20), "b"}
	if got, err := Parse(Format(tokens)); err != nil || !slices.Equal(got, tokens) {
		t.Errorf("Parse returned %d tokens, %v, want the long one and b", len(got), err)
	}
}

func FuzzParse(f *testing.F) {
	f.Add([]byte("aA== 0\n/w== 1\n"))
	f.Add([]byte(" 0\n"))
	f.Fuzz(func(t *testing.T, data []byte) {
		tokens, err := Parse(data)
		if err != nil {
			return
		}
		if got, err := Parse(Format(tokens)); err != nil || !slices.Equal(got, tokens) {
			t.Errorf("Parse(Format(%q)) = %q, %v, want the same tokens", tokens, got, err)
		}
	})
}
