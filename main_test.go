package main

import (
	"bytes"
	"errors"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
)

// TestMain runs the command itself if a test starts this program again to check the exit status.
func TestMain(m *testing.M) {
	if os.Getenv(runCommandVariable) != "" {
		main()
		return
	}
	os.Exit(m.Run())
}

const runCommandVariable = "BPE_TOKENIZER_TEST_RUN_COMMAND"

// trainVocabulary returns the path of a vocabulary whose first learned token is "ab".
func trainVocabulary(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "vocab.tiktoken")
	args := []string{"train", "-size", "257", "-vocab", path}
	if err := run(args, strings.NewReader("ab\nab\nab"), io.Discard); err != nil {
		t.Fatal(err)
	}
	return path
}

func writeFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "input")
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestRun(t *testing.T) {
	vocab := trainVocabulary(t)
	tests := []struct {
		name    string
		command string
		input   string
		want    string
	}{
		{"encode", "encode", "abc\n", "256 99 10\n"},
		{"encode nothing", "encode", "", "\n"},
		{"decode", "decode", "256 99\n\t10 255\n", "abc\n\xff"},
		{"decode nothing", "decode", "\n", ""},
		{"count", "count", "abc\n", "3\n"},
		{"count nothing", "count", "", "0\n"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var output bytes.Buffer
			args := []string{tt.command, "-vocab", vocab}
			if err := run(args, strings.NewReader(tt.input), &output); err != nil || output.String() != tt.want {
				t.Errorf("run(%q) with standard input = %q, %v, want %q", args, &output, err, tt.want)
			}
			output.Reset()
			args = append(args, writeFile(t, tt.input))
			unused := strings.NewReader("standard input")
			if err := run(args, unused, &output); err != nil || output.String() != tt.want {
				t.Errorf("run(%q) with a file = %q, %v, want %q", args, &output, err, tt.want)
			}
		})
	}
}

func TestTrainReplacesVocabulary(t *testing.T) {
	vocab := trainVocabulary(t)
	args := []string{"train", "-size", "258", "-vocab", vocab, writeFile(t, "xyz\nxyz\nxy")}
	if err := run(args, strings.NewReader(""), io.Discard); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(vocab)
	if err != nil {
		t.Fatal(err)
	}
	if want := "/w== 255\neHk= 256\neHl6 257\n"; !strings.HasSuffix(string(got), want) {
		t.Errorf("run(%q) wrote a vocabulary that ends with %q, want %q", args, got[max(0, len(got)-len(want)):], want)
	}
}

func TestTrainLimitsSize(t *testing.T) {
	vocab := filepath.Join(t.TempDir(), "vocab.tiktoken")
	args := []string{"train", "-size", "257", "-vocab", vocab}
	if err := run(args, strings.NewReader("xyz\nxyz\nxy"), io.Discard); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(vocab)
	if err != nil {
		t.Fatal(err)
	}
	if lines := bytes.Count(got, []byte("\n")); lines != 257 {
		t.Errorf("run(%q) wrote %d tokens, want 257", args, lines)
	}
}

func TestTrainKeepsPermissions(t *testing.T) {
	vocab := trainVocabulary(t)
	if err := os.Chmod(vocab, 0o700); err != nil {
		t.Fatal(err)
	}
	args := []string{"train", "-size", "300", "-vocab", vocab}
	if err := run(args, strings.NewReader("xyz"), io.Discard); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(vocab)
	if err != nil {
		t.Fatal(err)
	}
	if got := info.Mode().Perm(); got != 0o700 {
		t.Errorf("run(%q) left mode %#o, want 0700", args, got)
	}
}

func TestTrainReportsUnreadablePermissions(t *testing.T) {
	vocab := filepath.Join(t.TempDir(), "link")
	if err := os.Symlink(vocab, vocab); err != nil {
		t.Fatal(err)
	}
	args := []string{"train", "-size", "300", "-vocab", vocab}
	if err := run(args, strings.NewReader("ab"), io.Discard); !errors.Is(err, syscall.ELOOP) {
		t.Errorf("run(%q) with a link to itself = %v, want %v", args, err, syscall.ELOOP)
	}
	if got, want := fileNames(t, filepath.Dir(vocab)), []string{"link"}; !slices.Equal(got, want) {
		t.Errorf("directory has %q, want %q", got, want)
	}
}

func TestTrainKeepsFileWithTemporaryName(t *testing.T) {
	vocab := trainVocabulary(t)
	if err := os.WriteFile(vocab+".tmp", []byte("mine"), 0o600); err != nil {
		t.Fatal(err)
	}
	args := []string{"train", "-size", "300", "-vocab", vocab}
	if err := run(args, strings.NewReader("xyz"), io.Discard); !errors.Is(err, os.ErrExist) {
		t.Errorf("run(%q) error = %v, want %v", args, err, os.ErrExist)
	}
	if got, err := os.ReadFile(vocab + ".tmp"); err != nil || string(got) != "mine" {
		t.Errorf("temporary file = %q, %v, want %q", got, err, "mine")
	}
}

func TestTrainKeepsVocabularyIfInputIsMissing(t *testing.T) {
	vocab := trainVocabulary(t)
	want, err := os.ReadFile(vocab)
	if err != nil {
		t.Fatal(err)
	}
	args := []string{"train", "-size", "300", "-vocab", vocab, vocab + ".missing"}
	if err := run(args, strings.NewReader(""), io.Discard); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("run(%q) error = %v, want %v", args, err, os.ErrNotExist)
	}
	if got, err := os.ReadFile(vocab); err != nil || !bytes.Equal(got, want) {
		t.Errorf("vocabulary = %d bytes, %v, want the %d bytes from before", len(got), err, len(want))
	}
}

func TestTrainKeepsVocabularyIfWriteFails(t *testing.T) {
	vocab := trainVocabulary(t)
	want, err := os.ReadFile(vocab)
	if err != nil {
		t.Fatal(err)
	}
	// The shell limits the size of files to less than any vocabulary needs.
	cmd := exec.Command("sh", "-c", `ulimit -f 1 && exec "$0" "$@"`,
		os.Args[0], "train", "-size", "300", "-vocab", vocab)
	cmd.Env = append(os.Environ(), runCommandVariable+"=1")
	cmd.Stdin = strings.NewReader("xyz")
	output, err := cmd.CombinedOutput()
	if err == nil || !strings.Contains(string(output), syscall.EFBIG.Error()) {
		t.Errorf("train = %v and printed %q, want it to report %q", err, output, syscall.EFBIG)
	}
	if got, err := os.ReadFile(vocab); err != nil || !bytes.Equal(got, want) {
		t.Errorf("vocabulary = %d bytes, %v, want the %d bytes from before", len(got), err, len(want))
	}
	if got, want := fileNames(t, filepath.Dir(vocab)), []string{filepath.Base(vocab)}; !slices.Equal(got, want) {
		t.Errorf("directory has %q, want %q", got, want)
	}
}

func TestTrainCleansUpIfVocabularyIsDirectory(t *testing.T) {
	vocab := filepath.Join(t.TempDir(), "directory")
	if err := os.Mkdir(vocab, 0o700); err != nil {
		t.Fatal(err)
	}
	args := []string{"train", "-size", "300", "-vocab", vocab}
	if err := run(args, strings.NewReader("ab"), io.Discard); err == nil {
		t.Errorf("run(%q) succeeded, want an error", args)
	}
	if got, want := fileNames(t, filepath.Dir(vocab)), []string{filepath.Base(vocab)}; !slices.Equal(got, want) {
		t.Errorf("directory has %q, want %q", got, want)
	}
}

func fileNames(t *testing.T, dir string) []string {
	t.Helper()
	files, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	var names []string
	for _, file := range files {
		names = append(names, file.Name())
	}
	return names
}

func TestTrainCreatesVocabularyWithUsualPermissions(t *testing.T) {
	vocab := trainVocabulary(t)
	got, err := os.Stat(vocab)
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "usual")
	if err := os.WriteFile(path, nil, 0o666); err != nil {
		t.Fatal(err)
	}
	want, err := os.Stat(path)
	if err != nil {
		t.Fatal(err)
	}
	if got.Mode() != want.Mode() {
		t.Errorf("mode of the vocabulary = %v, want %v", got.Mode(), want.Mode())
	}
}

func TestHelp(t *testing.T) {
	for _, args := range [][]string{{"help"}, {"-h"}, {"--help"}, {"encode", "-h"}} {
		var output bytes.Buffer
		if err := run(args, strings.NewReader(""), &output); err != nil || output.String() != usage {
			t.Errorf("run(%q) = %q, %v, want the usage", args, &output, err)
		}
	}
}

func TestRunRejectsArguments(t *testing.T) {
	vocab := trainVocabulary(t)
	tests := []struct {
		name string
		args []string
	}{
		{"no command", nil},
		{"unknown command", []string{"merge"}},
		{"unknown option", []string{"encode", "-vocab", vocab, "-size", "300"}},
		{"no vocabulary", []string{"count"}},
		{"no vocabulary to train", []string{"train", "-size", "300"}},
		{"no size", []string{"train", "-vocab", vocab}},
		{"size that is too small", []string{"train", "-vocab", vocab, "-size", "255"}},
		{"empty file name", []string{"encode", "-vocab", vocab, ""}},
		{"two files", []string{"encode", "-vocab", vocab, "a", "b"}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := run(tt.args, strings.NewReader(""), io.Discard); !errors.Is(err, errUsage) {
				t.Errorf("run(%q) error = %v, want one about usage", tt.args, err)
			}
		})
	}
}

func TestRunNamesOptionAfterFile(t *testing.T) {
	args := []string{"encode", "words.txt", "-vocab", "v"}
	err := run(args, strings.NewReader(""), io.Discard)
	if err == nil || !strings.Contains(err.Error(), `unexpected argument "-vocab"`) {
		t.Errorf("run(%q) error = %v, want it to name -vocab as unexpected", args, err)
	}
}

func TestRunReportsFailure(t *testing.T) {
	vocab := trainVocabulary(t)
	missing := filepath.Join(t.TempDir(), "missing", "file")
	tests := []struct {
		name  string
		args  []string
		input string
	}{
		{"missing input", []string{"encode", "-vocab", vocab, missing}, ""},
		{"missing vocabulary", []string{"encode", "-vocab", missing}, ""},
		{"vocabulary in another format", []string{"count", "-vocab", writeFile(t, "{}")}, ""},
		{"vocabulary without all bytes", []string{"count", "-vocab", writeFile(t, "aA== 0\n")}, ""},
		{"vocabulary that can't be written", []string{"train", "-size", "300", "-vocab", missing}, "ab"},
		{"ID that isn't a number", []string{"decode", "-vocab", vocab}, "97 b"},
		{"unknown ID", []string{"decode", "-vocab", vocab}, "97 257"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var output bytes.Buffer
			err := run(tt.args, strings.NewReader(tt.input), &output)
			if err == nil || errors.Is(err, errUsage) {
				t.Errorf("run(%q) error = %v, want one that isn't about usage", tt.args, err)
			}
			if output.Len() > 0 {
				t.Errorf("run(%q) printed %q, want nothing", tt.args, &output)
			}
		})
	}
}

func TestExitStatus(t *testing.T) {
	vocab := trainVocabulary(t)
	tests := []struct {
		name string
		args []string
		want int
	}{
		{"success", []string{"count", "-vocab", vocab}, 0},
		{"failure", []string{"count", "-vocab", vocab + ".missing"}, 1},
		{"invalid arguments", []string{"count"}, 2},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cmd := exec.Command(os.Args[0], tt.args...)
			cmd.Env = append(os.Environ(), runCommandVariable+"=1")
			var stdout, stderr bytes.Buffer
			cmd.Stdout, cmd.Stderr = &stdout, &stderr
			var exitErr *exec.ExitError
			if err := cmd.Run(); err != nil && !errors.As(err, &exitErr) {
				t.Fatal(err)
			}
			if got := cmd.ProcessState.ExitCode(); got != tt.want {
				t.Errorf("bpe-tokenizer %q exited with status %d, want %d; it printed %s", tt.args, got, tt.want, &stderr)
			}
			if failed := tt.want != 0; (stderr.Len() > 0) != failed || (stdout.Len() > 0) == failed {
				t.Errorf("bpe-tokenizer %q printed %q and the errors %q, want only one of them", tt.args, &stdout, &stderr)
			}
		})
	}
}

// failingWriter fails every write.
type failingWriter struct{}

var errWrite = errors.New("disk full")

func (failingWriter) Write([]byte) (int, error) {
	return 0, errWrite
}

func TestRunReportsWriteError(t *testing.T) {
	vocab := trainVocabulary(t)
	for _, args := range [][]string{
		{"help"}, {"encode", "-vocab", vocab}, {"decode", "-vocab", vocab}, {"count", "-vocab", vocab},
	} {
		if err := run(args, strings.NewReader("97"), failingWriter{}); !errors.Is(err, errWrite) {
			t.Errorf("run(%q) error = %v, want %v", args, err, errWrite)
		}
	}
}
