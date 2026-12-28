package reflection

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

type CodeSwitchItem struct {
	Chinese     string `json:"chinese"`
	Target      string `json:"target"`
	Reading     string `json:"reading"`
	Explanation string `json:"explanation"`
}

type VocabItem struct {
	Word        string `json:"word"`
	Lang        string `json:"lang"`
	Reading     string `json:"reading"`
	Phonetic    string `json:"phonetic"`
	Translation string `json:"translation"`
	Tip         string `json:"tip"`
}

type ExpressionUpgrade struct {
	Original string `json:"original"`
	Natural  string `json:"natural"`
	Elevated string `json:"elevated"`
	Reading  string `json:"reading"`
	Why      string `json:"why"`
}

type Record struct {
	ID                 string              `json:"id"`
	CreatedAt          int64               `json:"createdAt"`
	TargetLang         string              `json:"targetLang"`
	ScenarioID         string              `json:"scenarioId"`
	ScenarioTitle      string              `json:"scenarioTitle"`
	TurnCount          int                 `json:"turnCount"`
	AvgScore           int                 `json:"avgScore"`
	Title              string              `json:"title"`
	SageLetter         string              `json:"sageLetter"`
	Strengths          []string            `json:"strengths"`
	ThinkingPatterns   []string            `json:"thinkingPatterns"`
	PronunciationRoots []string            `json:"pronunciationRoots"`
	CodeSwitchTop      []CodeSwitchItem    `json:"codeSwitchTop"`
	KeyUpgrades        []ExpressionUpgrade `json:"keyUpgrades"`
	NextPracticeGoal   string              `json:"nextPracticeGoal"`
	VocabSuggestions   []VocabItem         `json:"vocabSuggestions"`
	EngineUsed         string              `json:"engineUsed"`
}

type Store struct {
	mu      sync.RWMutex
	path    string
	records []Record
}

func NewStore(dataDir string) (*Store, error) {
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}
	s := &Store{
		path:    filepath.Join(dataDir, "reflections.json"),
		records: []Record{},
	}
	_ = s.load()
	return s, nil
}

func (s *Store) load() error {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return err
	}
	var list []Record
	if err := json.Unmarshal(raw, &list); err != nil {
		return err
	}
	sort.Slice(list, func(i, j int) bool { return list[i].CreatedAt > list[j].CreatedAt })
	s.records = list
	return nil
}

func (s *Store) persistLocked() error {
	raw, err := json.MarshalIndent(s.records, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func (s *Store) List() []Record {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]Record, len(s.records))
	copy(out, s.records)
	return out
}

func (s *Store) Get(id string) (Record, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()
	for _, r := range s.records {
		if r.ID == id {
			return r, true
		}
	}
	return Record{}, false
}

func (s *Store) Save(rec Record) (Record, error) {
	now := time.Now().UnixMilli()
	if rec.ID == "" {
		rec.ID = fmt.Sprintf("ref_%d", now)
	}
	if rec.CreatedAt == 0 {
		rec.CreatedAt = now
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.records = append([]Record{rec}, s.records...)
	if len(s.records) > 60 {
		s.records = s.records[:60]
	}
	if err := s.persistLocked(); err != nil {
		return rec, err
	}
	return rec, nil
}

func (s *Store) Delete(id string) (bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	next := make([]Record, 0, len(s.records))
	removed := false
	for _, r := range s.records {
		if r.ID == id {
			removed = true
			continue
		}
		next = append(next, r)
	}
	if removed {
		s.records = next
		return true, s.persistLocked()
	}
	return false, nil
}

// BuildMemoryPrompt distills the latest reflections into a concise mentor-memory note
// injected into Live & Turn system prompts so the Sage remembers the learner's recurring habits.
func (s *Store) BuildMemoryPrompt(maxRecent int) string {
	s.mu.RLock()
	defer s.mu.RUnlock()
	if len(s.records) == 0 {
		return ""
	}
	if maxRecent <= 0 || maxRecent > len(s.records) {
		maxRecent = len(s.records)
	}
	var thinking, pron, goals []string
	seen := map[string]bool{}
	addUnique := func(dst *[]string, items []string, limit int) {
		for _, it := range items {
			clean := strings.TrimSpace(it)
			if clean == "" || seen[clean] || len(*dst) >= limit {
				continue
			}
			seen[clean] = true
			*dst = append(*dst, clean)
		}
	}
	for i := 0; i < maxRecent; i++ {
		r := s.records[i]
		addUnique(&thinking, r.ThinkingPatterns, 3)
		addUnique(&pron, r.PronunciationRoots, 3)
		if g := strings.TrimSpace(r.NextPracticeGoal); g != "" && !seen[g] && len(goals) < 2 {
			seen[g] = true
			goals = append(goals, g)
		}
	}
	if len(thinking) == 0 && len(pron) == 0 && len(goals) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("Mentor's memory of this learner from recent sessions (use gently & naturally without sounding robotic):\n")
	if len(pron) > 0 {
		b.WriteString("- Pronunciation roots to watch: " + strings.Join(pron, "; ") + "\n")
	}
	if len(thinking) > 0 {
		b.WriteString("- Habitual phrasing/thinking patterns: " + strings.Join(thinking, "; ") + "\n")
	}
	if len(goals) > 0 {
		b.WriteString("- Current micro-practice focus: " + strings.Join(goals, "; ") + "\n")
	}
	return strings.TrimSpace(b.String())
}

// ExportMarkdown formats a reflection record as a clean study journal note.
func ExportMarkdown(r Record) string {
	var b strings.Builder
	date := time.UnixMilli(r.CreatedAt).Format("2006-01-02 15:04")
	b.WriteString(fmt.Sprintf("# 🦉 %s\n\n", r.Title))
	b.WriteString(fmt.Sprintf("> 时间：%s · 场景：%s · 对话 %d 轮 · 发音均分 %d 分\n\n", date, r.ScenarioTitle, r.TurnCount, r.AvgScore))
	if r.SageLetter != "" {
		b.WriteString("## 智者寄语\n\n" + r.SageLetter + "\n\n")
	}
	if len(r.Strengths) > 0 {
		b.WriteString("## 做得出色的地方\n\n")
		for _, s := range r.Strengths {
			b.WriteString("- " + s + "\n")
		}
		b.WriteString("\n")
	}
	if len(r.ThinkingPatterns) > 0 {
		b.WriteString("## 中式思维与表达惯性\n\n")
		for _, s := range r.ThinkingPatterns {
			b.WriteString("- " + s + "\n")
		}
		b.WriteString("\n")
	}
	if len(r.PronunciationRoots) > 0 {
		b.WriteString("## 发音根源突破点\n\n")
		for _, s := range r.PronunciationRoots {
			b.WriteString("- " + s + "\n")
		}
		b.WriteString("\n")
	}
	if len(r.KeyUpgrades) > 0 {
		b.WriteString("## 经典句精修对照\n\n")
		for _, u := range r.KeyUpgrades {
			b.WriteString(fmt.Sprintf("- **原句**：%s\n  - 日常地道：%s\n  - 优雅进阶：%s\n  - 点拨：%s\n", u.Original, u.Natural, u.Elevated, u.Why))
		}
		b.WriteString("\n")
	}
	if r.NextPracticeGoal != "" {
		b.WriteString("## 下次开口刻意练习\n\n- " + r.NextPracticeGoal + "\n")
	}
	return b.String()
}
