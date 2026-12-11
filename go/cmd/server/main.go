// neat3d server: serves the 3D graph worlds, JAX layouts, NEAT compression
// results (Pareto fronts + latent embeddings) and the Three.js viewer.
package main

import (
	"encoding/json"
	"fmt"
	"log"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

var root string

func dataDir() string  { return filepath.Join(root, "data") }
func resDir() string   { return filepath.Join(root, "results") }
func webDir() string   { return filepath.Join(root, "web") }

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	return json.Unmarshal(b, v)
}

type worldReq struct {
	Name string `json:"name"`
}

func handleWorld(w http.ResponseWriter, r *http.Request) {
	name := r.URL.Query().Get("name")
	if name == "" {
		http.Error(w, "name required", 400)
		return
	}
	var world, layout map[string]any
	if err := readJSON(filepath.Join(dataDir(), "world_"+name+".json"), &world); err != nil {
		http.Error(w, err.Error(), 404)
		return
	}
	if err := readJSON(filepath.Join(dataDir(), "layout_"+name+".json"), &layout); err != nil {
		http.Error(w, err.Error(), 404)
		return
	}
	json.NewEncoder(w).Encode(map[string]any{"world": world, "layout": layout})
}

func handleWorlds(w http.ResponseWriter, r *http.Request) {
	entries, _ := filepath.Glob(filepath.Join(dataDir(), "world_*.json"))
	names := []string{}
	for _, e := range entries {
		names = append(names, strings.TrimSuffix(strings.TrimPrefix(filepath.Base(e), "world_"), ".json"))
	}
	sort.Strings(names)
	json.NewEncoder(w).Encode(names)
}

func handleResults(w http.ResponseWriter, r *http.Request) {
	// summary.json may not exist yet; also list pareto files
	res := map[string]any{"pareto": []string{}, "embeddings": []string{}}
	if b, err := os.ReadFile(filepath.Join(resDir(), "summary.json")); err == nil {
		var s any
		if json.Unmarshal(b, &s) == nil {
			res["summary"] = s
		}
	}
	for _, pat := range []string{"pareto_*.json", "embedding_*.json", "summary_*.json"} {
		files, _ := filepath.Glob(filepath.Join(resDir(), pat))
		key := strings.Split(pat, "_")[0]
		list := []string{}
		for _, f := range files {
			list = append(list, filepath.Base(f))
		}
		sort.Strings(list)
		res[key] = list
	}
	json.NewEncoder(w).Encode(res)
}

func handlePareto(w http.ResponseWriter, r *http.Request) {
	f := r.URL.Query().Get("file")
	if f == "" || strings.Contains(f, "/") || strings.Contains(f, "..") {
		http.Error(w, "file required", 400)
		return
	}
	path := filepath.Join(resDir(), filepath.Base(f))
	b, err := os.ReadFile(path)
	if err != nil {
		http.Error(w, err.Error(), 404)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Write(b)
}

func handleEmbedding(w http.ResponseWriter, r *http.Request) {
	f := r.URL.Query().Get("file")
	if f == "" || strings.Contains(f, "..") {
		http.Error(w, "file required", 400)
		return
	}
	b, err := os.ReadFile(filepath.Join(resDir(), filepath.Base(f)))
	if err != nil {
		http.Error(w, err.Error(), 404)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Write(b)
}

func main() {
	root = os.Getenv("NEAT3D_ROOT")
	if root == "" {
		wd, _ := os.Getwd()
		root = filepath.Dir(wd) // go/cmd/server -> repo root
		if _, err := os.Stat(filepath.Join(root, "data")); err != nil {
			root = wd
		}
	}
	addr := os.Getenv("NEAT3D_ADDR")
	if addr == "" {
		addr = ":8080"
	}
	mux := http.NewServeMux()
	mux.HandleFunc("/api/worlds", handleWorlds)
	mux.HandleFunc("/api/world", handleWorld)
	mux.HandleFunc("/api/results", handleResults)
	mux.HandleFunc("/api/pareto", handlePareto)
	mux.HandleFunc("/api/embedding", handleEmbedding)
	mux.HandleFunc("/api/health", func(w http.ResponseWriter, r *http.Request) {
		fmt.Fprintf(w, `{"ok":true,"root":%q}`, root)
	})
	mux.Handle("/", http.FileServer(http.Dir(webDir())))
	log.Printf("neat3d server on %s (root=%s)", addr, root)
	log.Fatal(http.ListenAndServe(addr, mux))
}
