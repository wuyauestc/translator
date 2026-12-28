package profile

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

// PronunciationSkill tracks an evidence-backed pronunciation target separately per language.
// Only skills backed by L2+ real audio or server-verified L3 prosody evidence are stored.
type PronunciationSkill struct {
	ID                string   `json:"id"`
	Lang              string   `json:"lang"` // en | ja
	Skill             string   `json:"skill"`
	Target            string   `json:"target"`
	ObservedIssue     string   `json:"observedIssue"`
	Opportunities     int      `json:"opportunities"`
	SuspectedErrors   int      `json:"suspectedErrors"`
	ConfirmedSessions int      `json:"confirmedSessions"`
	LastSessionKey    string   `json:"lastSessionKey,omitempty"`
	LastEvalID        string   `json:"lastEvalId,omitempty"`
	Confidence        float64  `json:"confidence"`
	EvidenceLevel     string   `json:"evidenceLevel"` // L2 | L3 | L4
	Status            string   `json:"status"`        // watching | practicing | improving | mastered
	SuspectLegacy     bool     `json:"suspectLegacy,omitempty"`
	LegacyReviewed    bool     `json:"legacyReviewed,omitempty"` // persisted so user-confirmed legacy items never revert on restart
	Examples          []string `json:"examples"`
	UpdatedAt         int64    `json:"updatedAt"`
}

// CodeSwitchTarget tracks a Chinese bridge expression through real spaced retrieval stages:
// new -> reformulated -> short_term_recalled -> cross_session_recalled -> mastered
type CodeSwitchTarget struct {
	ID                  string `json:"id"`
	Lang                string `json:"lang"` // en | ja
	ChineseCue          string `json:"chineseCue"`
	Target              string `json:"target"`
	Reading             string `json:"reading"`
	Explanation         string `json:"explanation"`
	Stage               string `json:"stage"` // new | reformulated | short_term_recalled | cross_session_recalled | mastered
	Exposures           int    `json:"exposures"`
	AutonomousUses      int    `json:"autonomousUses"`
	DistinctSessions    int    `json:"distinctSessions"`
	LastRecallSessionID string `json:"lastRecallSessionId,omitempty"`
	NextDueAt           int64  `json:"nextDueAt"`
	CreatedAt           int64  `json:"createdAt"`
	UpdatedAt           int64  `json:"updatedAt"`
}

type PhrasingHabit struct {
	ID            string `json:"id"`
	Lang          string `json:"lang"` // en | ja
	Habit         string `json:"habit"`
	BetterPattern string `json:"betterPattern"`
	Occurrences   int    `json:"occurrences"`
	UpdatedAt     int64  `json:"updatedAt"`
}

type DrillStats struct {
	TotalListeningSessions int   `json:"totalListeningSessions"`
	TotalSpeakingSessions  int   `json:"totalSpeakingSessions"`
	ListeningTotal         int   `json:"listeningTotal"`
	ListeningRight         int   `json:"listeningRight"`
	SpeakingClear          int   `json:"speakingClear"`
	SpeakingReview         int   `json:"speakingReview"`
	LastDrillAt            int64 `json:"lastDrillAt"`
}

type Data struct {
	PronunciationSkills []PronunciationSkill `json:"pronunciationSkills"`
	CodeSwitchTargets   []CodeSwitchTarget   `json:"codeSwitchTargets"`
	PhrasingHabits      []PhrasingHabit      `json:"phrasingHabits"`
	DrillStats          DrillStats           `json:"drillStats"`
	ProcessedEvalIDs    []string             `json:"processedEvalIds,omitempty"`
	QuizProgress        map[string][2]int    `json:"quizProgress,omitempty"` // quizId -> [recordedTotal, recordedRight] for incremental saves
}

type Store struct {
	mu          sync.RWMutex
	path        string
	data        Data
	evalIDIndex map[string]bool
	nowFn       func() time.Time // injectable for deterministic unit testing!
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
			ProcessedEvalIDs:    []string{},
		},
		evalIDIndex: map[string]bool{},
		nowFn:       time.Now,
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
	if d.ProcessedEvalIDs == nil {
		d.ProcessedEvalIDs = []string{}
	}
	if d.QuizProgress == nil {
		d.QuizProgress = map[string][2]int{}
	}
	s.evalIDIndex = map[string]bool{}
	for _, id := range d.ProcessedEvalIDs {
		s.evalIDIndex[id] = true
	}
	// Preserve old records, but transparently flag suspect unverified legacy L3 drill records for user review
	// (ONLY if the user has NOT already reviewed & confirmed them!).
	for i := range d.PronunciationSkills {
		sk := &d.PronunciationSkills[i]
		if !sk.LegacyReviewed && sk.EvidenceLevel == "L3" && sk.LastEvalID == "" && sk.SuspectedErrors > 0 {
			sk.SuspectLegacy = true
		}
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
	return Data{
		PronunciationSkills: append([]PronunciationSkill{}, s.data.PronunciationSkills...),
		CodeSwitchTargets:   append([]CodeSwitchTarget{}, s.data.CodeSwitchTargets...),
		PhrasingHabits:      append([]PhrasingHabit{}, s.data.PhrasingHabits...),
		DrillStats:          s.data.DrillStats,
		ProcessedEvalIDs:    append([]string{}, s.data.ProcessedEvalIDs...),
	}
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

// ContainsTargetPhrase performs language-safe matching:
// - English: strict whole-word/phrase boundary matching (so "friendship" NEVER matches "ship"!)
// - Japanese: normalized phrase matching rejecting single-character false collisions.
func ContainsTargetPhrase(lang, text, target string) bool {
	t := strings.TrimSpace(target)
	u := strings.TrimSpace(text)
	if t == "" || u == "" {
		return false
	}
	if lang == "ja" || hasJapaneseRunes(t) {
		cleanU := stripPunctSpace(u)
		cleanT := stripPunctSpace(t)
		runesT := []rune(cleanT)
		if len(runesT) < 2 {
			return false
		}
		return strings.Contains(cleanU, cleanT)
	}
	// English whole-word / whole-phrase boundary match
	normT := norm(t)
	if len(normT) < 2 {
		return false
	}
	pattern := `(?i)(?:^|[^a-z0-9'])` + regexp.QuoteMeta(normT) + `(?:$|[^a-z0-9'])`
	re, err := regexp.Compile(pattern)
	if err != nil {
		return false
	}
	return re.MatchString(u)
}

func hasJapaneseRunes(s string) bool {
	for _, r := range s {
		if (r >= 0x3040 && r <= 0x30FF) || (r >= 0x4E00 && r <= 0x9FFF) {
			return true
		}
	}
	return false
}

func stripPunctSpace(s string) string {
	return strings.NewReplacer(
		" ", "", "\t", "", "\n", "", "　", "",
		"、", "", "。", "", "！", "", "？", "", "!", "", "?", "", ",", "", ".", "",
	).Replace(s)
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
	now := s.nowFn().UnixMilli()
	key := norm(target)

	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.CodeSwitchTargets {
		c := &s.data.CodeSwitchTargets[i]
		if c.Lang == lang && norm(c.Target) == key {
			c.Exposures++
			c.UpdatedAt = now
			if c.Stage == "mastered" {
				c.Stage = "reformulated"
			}
			c.NextDueAt = now + int64(3*time.Minute/time.Millisecond)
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

// MarkReformulated advances a bridge expression ONLY if spokenTranscript actually contains the target expression!
func (s *Store) MarkReformulated(lang, target, spokenTranscript string) bool {
	target = strings.TrimSpace(target)
	if target == "" || strings.TrimSpace(spokenTranscript) == "" {
		return false
	}
	if !ContainsTargetPhrase(lang, spokenTranscript, target) {
		return false
	}
	key := norm(target)
	now := s.nowFn().UnixMilli()
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.CodeSwitchTargets {
		c := &s.data.CodeSwitchTargets[i]
		if (lang == "" || c.Lang == lang) && norm(c.Target) == key {
			if c.Stage == "new" {
				c.Stage = "reformulated"
			}
			// Require at least 5 minutes before qualifying for short-term autonomous recall
			c.NextDueAt = now + int64(5*time.Minute/time.Millisecond)
			c.UpdatedAt = now
			_ = s.persistLocked()
			return true
		}
	}
	return false
}

// DetectAutonomousRecall checks whether the learner naturally produced any DUE tracked target expressions
// in their latest verbatim utterance, enforcing whole-word/phrase matching, NextDueAt, AND cross-session mastery!
func (s *Store) DetectAutonomousRecall(lang, verbatimText, sessionID string) []string {
	if strings.TrimSpace(verbatimText) == "" {
		return nil
	}
	now := s.nowFn().UnixMilli()
	if sessionID == "" {
		sessionID = s.nowFn().Format("2006-01-02")
	}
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
		if !ContainsTargetPhrase(c.Lang, verbatimText, c.Target) {
			continue
		}
		// Enforce real spaced retrieval: repeating in the same minute before NextDueAt does NOT advance mastery!
		if c.NextDueAt > 0 && now < c.NextDueAt {
			continue
		}
		// Repeating multiple times inside the exact same session never stacks distinct sessions!
		if c.LastRecallSessionID == sessionID && c.Stage != "new" && c.Stage != "reformulated" {
			continue
		}

		isNewSession := c.LastRecallSessionID != "" && c.LastRecallSessionID != sessionID
		c.AutonomousUses++
		if c.LastRecallSessionID != sessionID {
			c.DistinctSessions++
			c.LastRecallSessionID = sessionID
		}
		c.UpdatedAt = now

		switch {
		case c.DistinctSessions >= 3 && c.AutonomousUses >= 3:
			c.Stage = "mastered"
			c.NextDueAt = now + int64(14*24*time.Hour/time.Millisecond)
		case isNewSession || c.DistinctSessions >= 2:
			c.Stage = "cross_session_recalled"
			c.NextDueAt = now + int64(3*24*time.Hour/time.Millisecond)
		default:
			c.Stage = "short_term_recalled"
			// Must come back in a later session (>= 12h spacing) to reach cross_session_recalled!
			c.NextDueAt = now + int64(12*time.Hour/time.Millisecond)
		}
		recalled = append(recalled, c.Target)
		changed = true
	}
	if changed {
		_ = s.persistLocked()
	}
	return recalled
}

// RecordPronunciationObservation stores ONLY L2+ evidence-backed observations with optional idempotent evalID.
// Returns true if recorded, false if rejected (evidence < L2 or duplicate evalID).
func (s *Store) RecordPronunciationObservation(lang, issueType, word, tip, evidenceLevel, evalID string, isError bool) bool {
	if evidenceRank(evidenceLevel) < 2 {
		return false
	}
	issueType = strings.TrimSpace(issueType)
	word = strings.TrimSpace(word)
	if issueType == "" && word == "" {
		return false
	}
	if lang != "ja" {
		lang = "en"
	}
	skillName := issueType
	if skillName == "" {
		skillName = word
	}
	sessionKey := s.nowFn().Format("2006-01-02")
	now := s.nowFn().UnixMilli()
	key := norm(skillName)

	s.mu.Lock()
	defer s.mu.Unlock()
	if evalID != "" && s.evalIDIndex[evalID] {
		return false
	}
	if evalID != "" {
		s.evalIDIndex[evalID] = true
		s.data.ProcessedEvalIDs = append(s.data.ProcessedEvalIDs, evalID)
		if len(s.data.ProcessedEvalIDs) > 400 {
			old := s.data.ProcessedEvalIDs[0]
			delete(s.evalIDIndex, old)
			s.data.ProcessedEvalIDs = s.data.ProcessedEvalIDs[1:]
		}
	}

	for i := range s.data.PronunciationSkills {
		sk := &s.data.PronunciationSkills[i]
		// Phase 2.5.2 P1-2: NEVER merge fresh verified evidence into an unreviewed SuspectLegacy record!
		if sk.Lang == lang && !sk.SuspectLegacy && norm(sk.Skill) == key {
			sk.Opportunities++
			if isError {
				sk.SuspectedErrors++
			}
			if sk.LastSessionKey != sessionKey {
				sk.ConfirmedSessions++
				sk.LastSessionKey = sessionKey
			}
			if evalID != "" {
				sk.LastEvalID = evalID
				sk.SuspectLegacy = false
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
			return true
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
		LastEvalID:        evalID,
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
	return true
}

func (s *Store) RecordPhrasingHabit(lang, habit, betterPattern string) {
	habit = strings.TrimSpace(habit)
	if habit == "" {
		return
	}
	if lang != "ja" {
		lang = "en"
	}
	now := s.nowFn().UnixMilli()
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

// RecordListeningDrill saves listening discrimination quiz results independently (NEVER creates pronunciation errors!).
// Supports incremental answers within the same drill session (quizId high-water delta) while remaining 100% idempotent on repeat clicks!
func (s *Store) RecordListeningDrill(quizID string, total, right int) bool {
	if total <= 0 {
		return false
	}
	if right < 0 {
		right = 0
	}
	if right > total {
		right = total
	}
	now := s.nowFn().UnixMilli()
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.data.QuizProgress == nil {
		s.data.QuizProgress = map[string][2]int{}
	}

	deltaTotal := total
	deltaRight := right
	isNewSession := true
	if quizID != "" {
		prev, exists := s.data.QuizProgress[quizID]
		if exists {
			isNewSession = false
			if total <= prev[0] {
				return false
			}
			deltaTotal = total - prev[0]
			deltaRight = right - prev[1]
			if deltaRight < 0 {
				deltaRight = 0
			}
			if deltaRight > deltaTotal {
				deltaRight = deltaTotal
			}
		}
		if len(s.data.QuizProgress) > 300 && !exists {
			// Keep map bounded
			for k := range s.data.QuizProgress {
				delete(s.data.QuizProgress, k)
				break
			}
		}
		s.data.QuizProgress[quizID] = [2]int{total, right}
	}
	if isNewSession {
		s.data.DrillStats.TotalListeningSessions++
	}
	s.data.DrillStats.ListeningTotal += deltaTotal
	s.data.DrillStats.ListeningRight += deltaRight
	s.data.DrillStats.LastDrillAt = now
	_ = s.persistLocked()
	return true
}

// RecordVerifiedSpeakingDrill records ONLY a server-verified L3 prosody evaluation (idempotent via evalID).
// Status MUST be "clear" or "review_suggested" — "not_attempted" and "insufficient_evidence" are strictly rejected!
func (s *Store) RecordVerifiedSpeakingDrill(lang, skill, example, evalID, speakingStatus string) (recorded bool, duplicate bool) {
	if evalID == "" {
		return false, false
	}
	if speakingStatus != "clear" && speakingStatus != "review_suggested" {
		return false, false
	}
	s.mu.RLock()
	already := s.evalIDIndex[evalID]
	s.mu.RUnlock()
	if already {
		return false, true
	}

	isErr := speakingStatus == "review_suggested"
	tip := "L3 声学韵律（F0 走势与时长）复核正常"
	if isErr {
		tip = "L3 声学韵律检测到 F0 走向或时长差异，建议对照示范复听"
	}
	ok := s.RecordPronunciationObservation(lang, skill, example, tip, "L3", evalID, isErr)
	if !ok {
		return false, false
	}
	now := s.nowFn().UnixMilli()
	s.mu.Lock()
	s.data.DrillStats.TotalSpeakingSessions++
	if isErr {
		s.data.DrillStats.SpeakingReview++
	} else {
		s.data.DrillStats.SpeakingClear++
	}
	s.data.DrillStats.LastDrillAt = now
	_ = s.persistLocked()
	s.mu.Unlock()
	return true, false
}

// ReviewLegacySkill lets the user confirm or clear a suspect legacy pronunciation record.
func (s *Store) ReviewLegacySkill(id, action string) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.data.PronunciationSkills {
		if s.data.PronunciationSkills[i].ID == id {
			switch action {
			case "confirm":
				s.data.PronunciationSkills[i].SuspectLegacy = false
				s.data.PronunciationSkills[i].LegacyReviewed = true
				s.data.PronunciationSkills[i].UpdatedAt = s.nowFn().UnixMilli()
			case "delete":
				s.data.PronunciationSkills = append(s.data.PronunciationSkills[:i], s.data.PronunciationSkills[i+1:]...)
			default:
				return false
			}
			_ = s.persistLocked()
			return true
		}
	}
	return false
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
// excluding suspect legacy records so unverified data NEVER leaks into mentor prompts!
func (s *Store) BuildCompactMemoryPrompt(targetLang string) string {
	s.mu.RLock()
	defer s.mu.RUnlock()

	matchLang := func(l string) bool {
		return targetLang == "" || targetLang == "mixed" || l == targetLang
	}

	var prLines []string
	prCopy := append([]PronunciationSkill{}, s.data.PronunciationSkills...)
	sort.Slice(prCopy, func(i, j int) bool { return prCopy[i].Confidence > prCopy[j].Confidence })
	for _, sk := range prCopy {
		if !matchLang(sk.Lang) || sk.Status == "mastered" || sk.SuspectLegacy || sk.SuspectedErrors <= 0 {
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

	var csLines []string
	now := s.nowFn().UnixMilli()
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
