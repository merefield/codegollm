package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"path"
	"path/filepath"
	"strings"
	"unicode/utf8"
)

const (
	searchMaxEntries    = 10_000
	searchMaxFileBytes  = 1 << 20
	searchMaxTotalBytes = 32 << 20
	searchMaxResults    = 100
	searchMaxLineBytes  = 1024
	searchReadDirBatch  = 64
)

func validateSearchArgs(args map[string]string) error {
	list, hasList := args["list_files"]
	if hasList && list != "true" && list != "false" {
		return errors.New("list_files must be a boolean")
	}
	pattern, search := args["pattern"]
	if search && (pattern == "" || strings.ContainsAny(pattern, "\r\n")) {
		return errors.New("pattern must be nonempty and fit on one line")
	}
	if search && list == "true" {
		return errors.New("use either pattern or list_files")
	}
	return nil
}

// An empty pattern lists files. Text searches always have a nonempty pattern.
func searchWorkspace(ctx context.Context, rootPath, start, pattern string) (string, error) {
	start = filepath.ToSlash(start)
	if start != "." {
		for part := range strings.SplitSeq(start, "/") {
			if strings.HasPrefix(part, ".") {
				return "", errors.New("workspace search skips hidden paths")
			}
		}
	}
	root, err := os.OpenRoot(rootPath)
	if err != nil {
		return "", err
	}
	defer root.Close()

	var output strings.Builder
	results, scannedBytes := 0, 0
	err = walkSearchFiles(ctx, root, start, func(path string) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if scannedBytes >= searchMaxTotalBytes {
			return fs.SkipAll
		}
		if pattern == "" {
			fmt.Fprintln(&output, path)
			results++
			if results >= searchMaxResults {
				return fs.SkipAll
			}
			return nil
		}
		data, err := readSearchFile(root, path, min(searchMaxFileBytes, searchMaxTotalBytes-scannedBytes))
		if err != nil {
			return err
		}
		scannedBytes += len(data)
		if scannedBytes > searchMaxTotalBytes {
			return fs.SkipAll
		}
		if len(data) > searchMaxFileBytes || strings.ContainsRune(data, 0) || !utf8.ValidString(data) {
			return nil
		}
		lineNumber := 0
		for line := range strings.SplitSeq(data, "\n") {
			lineNumber++
			if err := ctx.Err(); err != nil {
				return err
			}
			line = strings.TrimSuffix(line, "\r")
			if strings.Contains(line, pattern) {
				fmt.Fprintf(&output, "%s:%d:%s\n", path, lineNumber, truncateWithMiddle(line, searchMaxLineBytes, "line"))
				results++
				if results >= searchMaxResults {
					return fs.SkipAll
				}
			}
		}
		return nil
	})
	if err != nil && err != fs.SkipAll {
		return output.String(), err
	}
	if err := ctx.Err(); err != nil {
		return output.String(), err
	}
	if err == fs.SkipAll || scannedBytes >= searchMaxTotalBytes {
		fmt.Fprintln(&output, "Workspace search limit reached. Narrow the path or pattern for more results.")
	} else if results == 0 {
		return "No matches.", nil
	}
	return output.String(), nil
}

func walkSearchFiles(ctx context.Context, root *os.Root, start string, visit func(string) error) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	info, err := root.Stat(filepath.FromSlash(start))
	if err != nil {
		return err
	}
	if info.Mode().IsRegular() {
		return visit(start)
	}
	if !info.IsDir() {
		return nil
	}

	remaining := searchMaxEntries
	dirs := []string{start}
	for len(dirs) > 0 {
		dir := dirs[0]
		dirs = dirs[1:]
		if err := ctx.Err(); err != nil {
			return err
		}
		file, err := root.Open(filepath.FromSlash(dir))
		if err != nil {
			return err
		}
		err = scanSearchDirectory(ctx, file.ReadDir, &remaining, func(entry fs.DirEntry) error {
			if strings.HasPrefix(entry.Name(), ".") {
				return nil
			}
			name := path.Join(dir, entry.Name())
			if entry.IsDir() {
				dirs = append(dirs, name)
			} else if entry.Type().IsRegular() {
				return visit(name)
			}
			return nil
		})
		file.Close()
		if err != nil {
			return err
		}
	}
	return nil
}

func scanSearchDirectory(ctx context.Context, readDir func(int) ([]fs.DirEntry, error), remaining *int, visit func(fs.DirEntry) error) error {
	for *remaining > 0 {
		if err := ctx.Err(); err != nil {
			return err
		}
		entries, err := readDir(min(searchReadDirBatch, *remaining))
		*remaining -= len(entries)
		for _, entry := range entries {
			if err := visit(entry); err != nil {
				return err
			}
		}
		if err == io.EOF {
			return nil
		}
		if err != nil {
			return err
		}
	}
	return fs.SkipAll
}

func readSearchFile(root *os.Root, path string, limit int) (string, error) {
	file, err := root.Open(filepath.FromSlash(path))
	if err != nil {
		return "", err
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, int64(limit)+1))
	return string(data), err
}
