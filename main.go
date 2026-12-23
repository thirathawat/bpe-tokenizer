// Command bpe-tokenizer learns a vocabulary of tokens from text, and converts text to and from
// token IDs.
package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strconv"
	"strings"

	"github.com/thirathawat/bpe-tokenizer/internal/bpe"
	"github.com/thirathawat/bpe-tokenizer/internal/vocabfile"
)

const usage = `Learn a vocabulary of tokens from text, and convert text to and from token IDs.

Usage:
  bpe-tokenizer train -size N -vocab VOCAB [FILE]    Learn up to N tokens and write them to VOCAB
  bpe-tokenizer encode -vocab VOCAB [FILE]           Print the token IDs of a text
  bpe-tokenizer decode -vocab VOCAB [FILE]           Print the text of token IDs
  bpe-tokenizer count -vocab VOCAB [FILE]            Print the number of tokens in a text
  bpe-tokenizer help                                 Print this help

Without FILE, the commands read standard input. N includes the 256 single bytes.
`

// errUsage marks an error in the command-line arguments.
var errUsage = errors.New("run \"bpe-tokenizer help\" for usage")

func main() {
	err := run(os.Args[1:], os.Stdin, os.Stdout)
	if err == nil {
		return
	}
	fmt.Fprintln(os.Stderr, "bpe-tokenizer:", err)
	if errors.Is(err, errUsage) {
		os.Exit(2)
	}
	os.Exit(1)
}

// run runs the command in args and writes its result to output.
func run(args []string, input io.Reader, output io.Writer) error {
	if len(args) == 0 {
		return fmt.Errorf("missing command: %w", errUsage)
	}
	name, args := args[0], args[1:]
	var runCommand func(options, io.Reader, io.Writer) error
	switch name {
	case "help", "-h", "-help", "--help":
		return printUsage(output)
	case "train":
		runCommand = train
	case "encode":
		runCommand = encode
	case "decode":
		runCommand = decode
	case "count":
		runCommand = count
	default:
		return fmt.Errorf("unknown command %q: %w", name, errUsage)
	}

	opts, err := parseOptions(name, args)
	if errors.Is(err, flag.ErrHelp) {
		return printUsage(output)
	}
	if err != nil {
		return fmt.Errorf("%s: %w: %w", name, err, errUsage)
	}
	return runCommand(opts, input, output)
}

func printUsage(output io.Writer) error {
	_, err := io.WriteString(output, usage)
	return err
}

// options are the arguments that follow the name of a command.
type options struct {
	// size is the largest size of the vocabulary to train. Other commands don't set it.
	size  int
	vocab string
	// file is the path of the input, or empty for standard input.
	file string
}

func parseOptions(command string, args []string) (options, error) {
	var opts options
	flags := flag.NewFlagSet(command, flag.ContinueOnError)
	// The caller reports errors and prints the usage.
	flags.SetOutput(io.Discard)
	flags.StringVar(&opts.vocab, "vocab", "", "")
	if command == "train" {
		flags.IntVar(&opts.size, "size", 0, "")
	}
	if err := flags.Parse(args); err != nil {
		return options{}, err
	}
	if flags.NArg() > 1 {
		return options{}, fmt.Errorf("unexpected argument %q", flags.Arg(1))
	}
	if opts.vocab == "" {
		return options{}, errors.New("-vocab is required")
	}
	if command == "train" && opts.size < bpe.MinSize {
		return options{}, fmt.Errorf("-size must be at least %d", bpe.MinSize)
	}
	if flags.NArg() == 1 && flags.Arg(0) == "" {
		return options{}, errors.New("FILE is empty")
	}
	opts.file = flags.Arg(0)
	return opts, nil
}

func train(opts options, input io.Reader, _ io.Writer) error {
	text, err := readInput(opts.file, input)
	if err != nil {
		return err
	}
	vocabulary, err := bpe.Train(text, opts.size)
	if err != nil {
		return err
	}
	return replaceFile(opts.vocab, vocabfile.Format(vocabulary.Tokens()))
}

// replaceFile writes data to the file at path, and keeps the permissions of an existing file. If
// it fails, the existing file stays as it was. It writes to path.tmp first, and fails if there is
// such a file, because it can be the user's.
func replaceFile(path string, data []byte) (err error) {
	temporary := path + ".tmp"
	file, err := os.OpenFile(temporary, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o666)
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, os.Remove(temporary))
		}
	}()
	existing, err := os.Stat(path)
	if err == nil {
		err = file.Chmod(existing.Mode().Perm())
	}
	if err == nil || errors.Is(err, os.ErrNotExist) {
		_, err = file.Write(data)
	}
	if err := errors.Join(err, file.Close()); err != nil {
		return err
	}
	return os.Rename(temporary, path)
}

func encode(opts options, input io.Reader, output io.Writer) error {
	ids, err := encodeInput(opts, input)
	if err != nil {
		return err
	}
	var line []byte
	for i, id := range ids {
		if i > 0 {
			line = append(line, ' ')
		}
		line = strconv.AppendInt(line, int64(id), 10)
	}
	_, err = output.Write(append(line, '\n'))
	return err
}

func count(opts options, input io.Reader, output io.Writer) error {
	ids, err := encodeInput(opts, input)
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(output, len(ids))
	return err
}

func encodeInput(opts options, input io.Reader) ([]int, error) {
	vocabulary, err := readVocabulary(opts.vocab)
	if err != nil {
		return nil, err
	}
	text, err := readInput(opts.file, input)
	if err != nil {
		return nil, err
	}
	return vocabulary.Encode(text), nil
}

func decode(opts options, input io.Reader, output io.Writer) error {
	vocabulary, err := readVocabulary(opts.vocab)
	if err != nil {
		return err
	}
	list, err := readInput(opts.file, input)
	if err != nil {
		return err
	}
	var ids []int
	for field := range strings.FieldsSeq(list) {
		id, err := strconv.Atoi(field)
		if err != nil {
			return fmt.Errorf("%.50q isn't a token ID", field)
		}
		ids = append(ids, id)
	}
	text, err := vocabulary.Decode(ids)
	if err != nil {
		return err
	}
	_, err = output.Write(text)
	return err
}

func readVocabulary(path string) (*bpe.Vocabulary, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	tokens, err := vocabfile.Parse(data)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	vocabulary, err := bpe.NewVocabulary(tokens)
	if err != nil {
		return nil, fmt.Errorf("read %s: %w", path, err)
	}
	return vocabulary, nil
}

// readInput returns the content of the file at path, or all of input if path is empty.
func readInput(path string, input io.Reader) (string, error) {
	if path == "" {
		text, err := io.ReadAll(input)
		return string(text), err
	}
	text, err := os.ReadFile(path)
	return string(text), err
}
