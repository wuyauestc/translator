package profile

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

// PronunciationSkill tracks an evidence-backed pronunciation target separately per language.
// Only skills backed by L2+ audio evidence and repeated confirmation are promoted into mentor memory.
type PronunciationSkill struct {
	ID                   string   `json:"id"`
	Lang                 string   `json:"lang"` // en | ja
	Skill                string   `json:"skill"`
	Target               string   `json:"target"` // e.g. /θ/, 長音, 促音, 重音
	ObservedIssue        string   `json:"observedIssue"`
	Opportunities        int      `json:"opportunities"`
	SuspectedErrors      int      `json:"suspectedErrors"`
	ConfirmedSessions    int      `json:"confirmedSessions"`
	LastSessionKey       string   `json:"lastSessionKey,omitempty"`
	Confidence           float64  `json:"confidence"`
	EvidenceLevel        string   `json:"evidenceLevel"` // L2 | L3 | L4
	Status               string   `json:"status"`        // watching | practicing | improving | mastered
	Examples             []string `json:"examples"`
	UpdatedAt            int64    `json:"updatedAt"`
}

// CodeSwitchTarget tracks a Chinese bridge expression the learner fell back to,
// powering Reformulation (主动重述) and Spaced Retrieval (延迟复现).
type CodeSwitchTarget struct {
	ID             string `json:"id"`
	Lang           string `json:"lang"` // en | ja
	ChineseCue     string `json:"chineseCue"`
	Target         string `json:"target"`
	Reading        string `json:"reading"`
	Explanation    string `json:"explanation"`
	Stage          string `json:"stage"` // new | reformulated | recalled | mastered
	Exposures      int    `json:"exposures"`
	AutonomousUses int    `json:"autonomousUses"`
	NextDueAt      int64  `json:"nextDueAt"`
	CreatedAt      int64  `json:"createdAt"`
	UpdatedAt      int64  `json:"updatedAt"`
}

// PhrasingHabit tracks recurring structural / phrasing patterns per language.
type PhrasingHabit struct {
	ID            string `json:"id"`
	Lang          string `json:"lang"` // en | ja
	Habit         string `json:"habit"`
	BetterPattern string `json:"betterPattern"`
	Occurrences   int    `json:"occurrences"`
	UpdatedAt     int64  `json:"updatedAt"`
}

type DrillStats struct {
	TotalSessions  int   `json:"totalSessions"`
	ListeningTotal int   `json:"listeningTotal"`
	ListeningRight int   `json:"listeningRight"`
	SpeakingPassed int   `json:"speakingPassed"`
	LastDrillAt    int64 `json:"lastDrillAt"`
}

type Data struct {
	PronunciationSkills []PronunciationSkill `json:"pronunciationSkills"`
	CodeSwitchTargets   []CodeSwitchTarget   `json:"codeSwitchTargets"`
	PhrasingHabits      []PhrasingHabit      `json:"phrasingHabits"`
	DrillStats          DrillStats           `json:"drillStats"`
}

type Store struct {
	mu   sync.RWMutex
	path string
	data Data
}

func NewStore(dataDir string) (*Store, error) {
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}
	s := &Store{
		path: filepath.Join(dataDir, "profile.json"),
		data: Data{
			PronunciationSkills: []PronunciationSkill{},
			CodeSwitchTargets:   []CodeSwitchTarget{},
			PhrasingHabits:      []PhrasingHabit{},
		},
	}
	_ = s.load()
	return s, nil
}

func (s *Store) load() error {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return err
	}
	var d Data
	if err := json.Unmarshal(raw, &d); err != nil {
		return err
	}
	if d.PronunciationSkills == nil {
		d.PronunciationSkills = []PronunciationSkill{}
	}
	if d.CodeSwitchTargets == nil {
		d.CodeSwitchTargets = []CodeSwitchTarget{}
	}
	if d.PhrasingHabits == nil {
		d.PhrasingHabits = []PhrasingHabit{}
	}
	s.data = d
	return nil
}

func (s *Store) persistLocked() error {
	raw, err := json.MarshalIndent(s.data, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func (s *Store) Snapshot() Data {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := Data{
		PronunciationSkills: append([]PronunciationSkill{}, s.data.PronunciationSkills...),
		CodeSwitchTargets:   append([]CodeSwitchTarget{}, s.data.CodeSwitchTargets...),
		PhrasingHabits:      append([]PhrasingHabit{}, s.data.PhrasingHabits...),
		DrillStats:          s.data.DrillStats,
	}
	return out
}

func norm(s string) string {
	return strings.ToLower(strings.Join(strings.Fields(strings.TrimSpace(s)), " "))
}

func evidenceRank(ev string) int {
	switch strings.ToUpper(strings.TrimSpace(ev)) {
	case "L4":
		return 4
	case "L3":
		return 3
	case "L2":
		return 2
	case "L1":
		return 1
	default:
		return 0
	}
}

// RecordCodeSwitch registers a Chinese-to-target bridge expression into the Spaced Retrieval queue.
func (s *Store) RecordCodeSwitch(lang, chineseCue, target, reading, explanation string) {
	target = strings.TrimSpace(target)
	chineseCue = strings.TrimSpace(chineseCue)
	if target == "" || chineseCue == "" {
		return
	}
	if lang != "ja" {
		lang = "en"
	}
	now := time.Now().UnixMilli()
	key := norm(target)

	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.CodeSwitchTargets {
		c := &s.data.CodeSwitchTargets[i]
		if c.Lang == lang && norm(c.Target) == key {
			c.Exposures++
			c.UpdatedAt = now
			if c.Stage == "mastered" {
				c.Stage = "practicing"
			}
			c.NextDueAt = now + int64(5*time.Minute/time.Millisecond)
			_ = s.persistLocked()
			return
		}
	}
	item := CodeSwitchTarget{
		ID:          fmt.Sprintf("cs_%d_%d", now, len(s.data.CodeSwitchTargets)+1),
		Lang:        lang,
		ChineseCue:  chineseCue,
		Target:      target,
		Reading:     strings.TrimSpace(reading),
		Explanation: strings.TrimSpace(explanation),
		Stage:       "new",
		Exposures:   1,
		NextDueAt:   now + int64(3*time.Minute/time.Millisecond),
		CreatedAt:   now,
		UpdatedAt:   now,
	}
	s.data.CodeSwitchTargets = append([]CodeSwitchTarget{item}, s.data.CodeSwitchTargets...)
	if len(s.data.CodeSwitchTargets) > 80 {
		s.data.CodeSwitchTargets = s.data.CodeSwitchTargets[:80]
	}
	_ = s.persistLocked()
}

// MarkReformulated advances a code-switch expression after the learner immediately re-speaks it without Chinese.
func (s *Store) MarkReformulated(lang, target string) {
	key := norm(target)
	if key == "" {
		return
	}
	now := time.Now().UnixMilli()
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.CodeSwitchTargets {
		c := &s.data.CodeSwitchTargets[i]
		if (lang == "" || c.Lang == lang) && (norm(c.Target) == key || strings.Contains(key, norm(c.Target))) {
			if c.Stage == "new" {
				c.Stage = "reformulated"
			}
			c.NextDueAt = now + int64(24*time.Hour/time.Millisecond)
			c.UpdatedAt = now
			_ = s.persistLocked()
			return
		}
	}
}

// DetectAutonomousRecall checks whether the learner naturally produced any tracked target expressions
// in their latest verbatim utterance, advancing spaced retrieval intervals.
func (s *Store) DetectAutonomousRecall(lang, verbatimText string) []string {
	low := norm(verbatimText)
	if low == "" {
		return nil
	}
	now := time.Now().UnixMilli()
	var recalled []string
	changed := false

	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.CodeSwitchTargets {
		c := &s.data.CodeSwitchTargets[i]
		if c.Stage == "mastered" {
			continue
		}
		if lang != "" && lang != "mixed" && c.Lang != lang {
			continue
		}
		tk := norm(c.Target)
		if len([]rune(tk)) < 2 {
			continue
		}
		if strings.Contains(low, tk) {
			c.AutonomousUses++
			c.UpdatedAt = now
			switch {
			case c.AutonomousUses >= 3:
				c.Stage = "mastered"
				c.NextDueAt = now + int64(14*24*time.Hour/time.Millisecond)
			case c.AutonomousUses == 2:
				c.Stage = "recalled"
				c.NextDueAt = now + int64(3*24*time.Hour/time.Millisecond)
			default:
				c.Stage = "recalled"
				c.NextDueAt = now + int64(24*time.Hour/time.Millisecond)
			}
			recalled = append(recalled, c.Target)
			changed = true
		}
	}
	if changed {
		_ = s.persistLocked()
	}
	return recalled
}

// RecordPronunciationObservation stores ONLY L2+ evidence-backed pronunciation observations (never L0/L1!).
func (s *Store) RecordPronunciationObservation(lang, issueType, word, tip, evidenceLevel string, isError bool) {
	if evidenceRank(evidenceLevel) < 2 {
		// Strict evidence gate: NEVER pollute pronunciation profile from L0/L1 text-only guesses!
		return
	}
	issueType = strings.TrimSpace(issueType)
	word = strings.TrimSpace(word)
	if issueType == "" && word == "" {
		return
	}
	if lang != "ja" {
		lang = "en"
	}
	skillName := issueType
	if skillName == "" {
		skillName = word
	}
	sessionKey := time.Now().Format("2006-01-02")
	now := time.Now().UnixMilli()
	key := norm(skillName)

	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.PronunciationSkills {
		sk := &s.data.PronunciationSkills[i]
		if sk.Lang == lang && norm(sk.Skill) == key {
			sk.Opportunities++
			if isError {
				sk.SuspectedErrors++
			}
			if sk.LastSessionKey != sessionKey {
				sk.ConfirmedSessions++
				sk.LastSessionKey = sessionKey
			}
			if evidenceRank(evidenceLevel) > evidenceRank(sk.EvidenceLevel) {
				sk.EvidenceLevel = evidenceLevel
			}
			if sk.ConfirmedSessions >= 3 && evidenceRank(sk.EvidenceLevel) >= 3 {
				sk.EvidenceLevel = "L4"
			}
			if word != "" && len(sk.Examples) < 5 {
				found := false
				for _, ex := range sk.Examples {
					if norm(ex) == norm(word) {
						found = true
						break
					}
				}
				if !found {
					sk.Examples = append(sk.Examples, word)
				}
			}
			if tip != "" {
				sk.ObservedIssue = strings.TrimSpace(tip)
			}
			ratio := float64(sk.SuspectedErrors) / float64(max(1, sk.Opportunities))
			sk.Confidence = minFloat(0.95, 0.35+0.15*float64(sk.ConfirmedSessions)+0.15*float64(evidenceRank(sk.EvidenceLevel)-1))
			switch {
			case sk.Opportunities >= 6 && ratio < 0.25:
				sk.Status = "mastered"
			case sk.ConfirmedSessions >= 2 || evidenceRank(sk.EvidenceLevel) >= 3:
				sk.Status = "practicing"
			default:
				sk.Status = "watching"
			}
			sk.UpdatedAt = now
			_ = s.persistLocked()
			return
		}
	}

	errCnt := 0
	if isError {
		errCnt = 1
	}
	examples := []string{}
	if word != "" {
		examples = append(examples, word)
	}
	status := "watching"
	if evidenceRank(evidenceLevel) >= 3 {
		status = "practicing"
	}
	sk := PronunciationSkill{
		ID:                fmt.Sprintf("pr_%d_%d", now, len(s.data.PronunciationSkills)+1),
		Lang:              lang,
		Skill:             skillName,
		Target:            skillName,
		ObservedIssue:     strings.TrimSpace(tip),
		Opportunities:     1,
		SuspectedErrors:   errCnt,
		ConfirmedSessions: 1,
		LastSessionKey:    sessionKey,
		Confidence:        0.45,
		EvidenceLevel:     evidenceLevel,
		Status:            status,
		Examples:          examples,
		UpdatedAt:         now,
	}
	s.data.PronunciationSkills = append([]PronunciationSkill{sk}, s.data.PronunciationSkills...)
	if len(s.data.PronunciationSkills) > 40 {
		s.data.PronunciationSkills = s.data.PronunciationSkills[:40]
	}
	_ = s.persistLocked()
}

// RecordPhrasingHabit records a recurring expression pattern (valid even at L0/L1 since it's textual).
func (s *Store) RecordPhrasingHabit(lang, habit, betterPattern string) {
	habit = strings.TrimSpace(habit)
	if habit == "" {
		return
	}
	if lang != "ja" {
		lang = "en"
	}
	now := time.Now().UnixMilli()
	key := norm(habit)
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.PhrasingHabits {
		h := &s.data.PhrasingHabits[i]
		if h.Lang == lang && norm(h.Habit) == key {
			h.Occurrences++
			if betterPattern != "" {
				h.BetterPattern = strings.TrimSpace(betterPattern)
			}
			h.UpdatedAt = now
			_ = s.persistLocked()
			return
		}
	}
	s.data.PhrasingHabits = append([]PhrasingHabit{{
		ID:            fmt.Sprintf("ph_%d_%d", now, len(s.data.PhrasingHabits)+1),
		Lang:          lang,
		Habit:         habit,
		BetterPattern: strings.TrimSpace(betterPattern),
		Occurrences:   1,
		UpdatedAt:     now,
	}}, s.data.PhrasingHabits...)
	if len(s.data.PhrasingHabits) > 40 {
		s.data.PhrasingHabits = s.data.PhrasingHabits[:40]
	}
	_ = s.persistLocked()
}

// RecordDrillOutcome updates structured drill stats and pronunciation mastery after a Minimal Pairs or Japanese Mora drill.
func (s *Store) RecordDrillOutcome(lang, skill, example string, listeningTotal, listeningRight int, speakingPassed bool) {
	now := time.Now().UnixMilli()
	s.mu.Lock()
	s.data.DrillStats.TotalSessions++
	s.data.DrillStats.ListeningTotal += listeningTotal
	s.data.DrillStats.ListeningRight += listeningRight
	if speakingPassed {
		s.data.DrillStats.SpeakingPassed++
	}
	s.data.DrillStats.LastDrillAt = now
	_ = s.persistLocked()
	s.mu.Unlock()

	if skill != "" {
		tip := "专项声学微练已通过，继续保持"
		if !speakingPassed {
			tip = "专项声学微练待巩固，注意对比示范音高与时长"
		}
		s.RecordPronunciationObservation(lang, skill, example, tip, "L3", !speakingPassed)
	}
}

func (s *Store) DeleteItem(kind, id string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	changed := false
	switch kind {
	case "pronunciation":
		next := make([]PronunciationSkill, 0, len(s.data.PronunciationSkills))
		for _, it := range s.data.PronunciationSkills {
			if it.ID == id {
				changed = true
				continue
			}
			next = append(next, it)
		}
		s.data.PronunciationSkills = next
	case "codeswitch":
		next := make([]CodeSwitchTarget, 0, len(s.data.CodeSwitchTargets))
		for _, it := range s.data.CodeSwitchTargets {
			if it.ID == id {
				changed = true
				continue
			}
			next = append(next, it)
		}
		s.data.CodeSwitchTargets = next
	case "habit":
		next := make([]PhrasingHabit, 0, len(s.data.PhrasingHabits))
		for _, it := range s.data.PhrasingHabits {
			if it.ID == id {
				changed = true
				continue
			}
			next = append(next, it)
		}
		s.data.PhrasingHabits = next
	}
	if changed {
		_ = s.persistLocked()
	}
	return changed
}

// BuildCompactMemoryPrompt generates a tight, language-scoped mentor memory snippet (~80-120 tokens)
// safe for 4K offline local-LLM context budgets!
func (s *Store) BuildCompactMemoryPrompt(targetLang string) string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	matchLang := func(l string) bool {
		return targetLang == "" || targetLang == "mixed" || l == targetLang
	}

	// 1. Confirmed / practicing pronunciation skills (ONLY L2+ with >=2 sessions or L3+)
	var prLines []string
	prCopy := append([]PronunciationSkill{}, s.data.PronunciationSkills...)
	sort.Slice(prCopy, func(i, j int) bool { return prCopy[i].Confidence > prCopy[j].Confidence })
	for _, sk := range prCopy {
		if !matchLang(sk.Lang) || sk.Status == "mastered" {
			continue
		}
		if sk.ConfirmedSessions < 2 && evidenceRank(sk.EvidenceLevel) < 3 {
			continue
		}
		prLines = append(prLines, fmt.Sprintf("%s [%s, %d/%d]", sk.Skill, sk.EvidenceLevel, sk.SuspectedErrors, sk.Opportunities))
		if len(prLines) >= 2 {
			break
		}
	}

	// 2. Due Spaced Retrieval expressions (create a natural conversational chance to use them!)
	var csLines []string
	now := time.Now().UnixMilli()
	for _, c := range s.data.CodeSwitchTargets {
		if !matchLang(c.Lang) || c.Stage == "mastered" {
			continue
		}
		if c.NextDueAt <= now || c.Stage == "new" || c.Stage == "reformulated" {
			csLines = append(csLines, fmt.Sprintf("%s (%s)", c.Target, c.ChineseCue))
			if len(csLines) >= 3 {
				break
			}
		}
	}

	// 3. Top phrasing habits
	var habitLines []string
	for _, h := range s.data.PhrasingHabits {
		if !matchLang(h.Lang) {
			continue
		}
		habitLines = append(habitLines, h.Habit)
		if len(habitLines) >= 2 {
			break
		}
	}

	if len(prLines) == 0 && len(csLines) == 0 && len(habitLines) == 0 {
		return ""
	}
	var b strings.Builder
	b.WriteString("Structured learner profile (compact memory — apply gently and naturally):\n")
	if len(csLines) > 0 {
		b.WriteString("- Spaced-retrieval expressions to gently elicit in conversation: " + strings.Join(csLines, "; ") + "\n")
	}
	if len(prLines) > 0 {
		b.WriteString("- Verified pronunciation focuses: " + strings.Join(prLines, "; ") + "\n")
	}
	if len(habitLines) > 0 {
		b.WriteString("- Phrasing habits to refine: " + strings.Join(habitLines, "; ") + "\n")
	}
	return strings.TrimSpace(b.String())
}

func minFloat(a, b float64) float64 {
	if a < b {
		return a
	}
	return b
}
