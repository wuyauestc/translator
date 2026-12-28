package profile

import (
	"testing"
	"time"
)

func TestEvidenceGatedProfileAndIdempotentDrills(t *testing.T) {
	st, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	// 1. L0/L1 observations MUST be ignored
	st.RecordPronunciationObservation("en", "重音", "library", "fake tip", "L0", "", true)
	st.RecordPronunciationObservation("en", "辅音", "think", "fake tip", "L1", "", true)
	if len(st.Snapshot().PronunciationSkills) != 0 {
		t.Fatalf("expected L0/L1 observations to be rejected, got %+v", st.Snapshot().PronunciationSkills)
	}

	// 2. Drill without recording (not_attempted / insufficient_evidence / empty evalID) MUST NOT write pronunciation weakness!
	if rec, _ := st.RecordVerifiedSpeakingDrill("en", "英语咬舌音 /θ/ vs /s/", "think", "", "not_attempted"); rec {
		t.Fatalf("not_attempted MUST NOT be recorded")
	}
	if rec, _ := st.RecordVerifiedSpeakingDrill("en", "英语咬舌音 /θ/ vs /s/", "think", "eval_1", "insufficient_evidence"); rec {
		t.Fatalf("insufficient_evidence MUST NOT be recorded")
	}
	// Listening quiz ONLY updates listening stats — NEVER pronunciation weakness!
	if !st.RecordListeningDrill("quiz_1", 4, 3) {
		t.Fatalf("expected listening quiz to be recorded")
	}
	if st.RecordListeningDrill("quiz_1", 4, 3) {
		t.Fatalf("duplicate listening quiz ID MUST be ignored")
	}
	if len(st.Snapshot().PronunciationSkills) != 0 {
		t.Fatalf("listening quiz or unattempted drill MUST NOT create pronunciation skills: %+v", st.Snapshot().PronunciationSkills)
	}

	// 3. Verified speaking eval IS recorded ONCE; duplicate clicks are strictly idempotent!
	rec1, dup1 := st.RecordVerifiedSpeakingDrill("ja", "日语长音拍长", "おばあさん", "eval_ja_1", "review_suggested")
	rec2, dup2 := st.RecordVerifiedSpeakingDrill("ja", "日语长音拍长", "おばあさん", "eval_ja_1", "review_suggested")
	if !rec1 || dup1 {
		t.Fatalf("first verified eval should record cleanly: rec=%v dup=%v", rec1, dup1)
	}
	if rec2 || !dup2 {
		t.Fatalf("second identical evalID MUST be rejected as duplicate: rec=%v dup=%v", rec2, dup2)
	}
	skills := st.Snapshot().PronunciationSkills
	if len(skills) != 1 || skills[0].Opportunities != 1 || skills[0].SuspectedErrors != 1 {
		t.Fatalf("expected exactly 1 opportunity and 1 error after duplicate save, got %+v", skills)
	}
	// Language isolation: ja skill must not leak into en memory
	if st.BuildCompactMemoryPrompt("en") != "" {
		t.Fatalf("ja skill leaked into en memory!")
	}
	if st.BuildCompactMemoryPrompt("ja") == "" {
		t.Fatalf("verified L3 ja skill should appear in ja memory")
	}
}

func TestWordBoundaryAndSpacedRetrievalMastery(t *testing.T) {
	st, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	clock := time.Date(2026, 12, 28, 10, 0, 0, 0, time.UTC)
	st.nowFn = func() time.Time { return clock }

	st.RecordCodeSwitch("en", "轮船", "ship", "/ʃɪp/", "轮船")

	// Reformulation MUST fail if user did NOT actually say the target word!
	if st.MarkReformulated("en", "ship", "I like friendship very much.") {
		t.Fatalf("substring 'friendship' MUST NOT satisfy reformulation of 'ship'!")
	}
	if !st.MarkReformulated("en", "ship", "The ship is leaving tonight.") {
		t.Fatalf("expected valid whole-word reformulation of 'ship' to succeed")
	}

	// Substring 'friendship' MUST NOT trigger autonomous recall even after due time!
	clock = clock.Add(10 * time.Minute)
	if got := st.DetectAutonomousRecall("en", "Our friendship matters.", "sess_1"); len(got) != 0 {
		t.Fatalf("substring 'friendship' falsely recalled 'ship': %v", got)
	}

	// Valid recall in session 1 after 10 min -> short_term_recalled
	if got := st.DetectAutonomousRecall("en", "That ship looks huge.", "sess_1"); len(got) != 1 {
		t.Fatalf("expected short-term recall of 'ship', got %v", got)
	}
	// Repeating 3 times in the same minute / same session MUST NOT promote to mastered!
	st.DetectAutonomousRecall("en", "The ship sailed.", "sess_1")
	st.DetectAutonomousRecall("en", "Another ship arrived.", "sess_1")
	if st.Snapshot().CodeSwitchTargets[0].Stage != "short_term_recalled" {
		t.Fatalf("same-session repeats MUST NOT promote stage, got %s", st.Snapshot().CodeSwitchTargets[0].Stage)
	}

	// Next day (session 2) -> cross_session_recalled
	clock = clock.Add(24 * time.Hour)
	if got := st.DetectAutonomousRecall("en", "We boarded the ship early.", "sess_2"); len(got) != 1 {
		t.Fatalf("expected cross-session recall in sess_2")
	}
	if st.Snapshot().CodeSwitchTargets[0].Stage != "cross_session_recalled" {
		t.Fatalf("expected cross_session_recalled, got %s", st.Snapshot().CodeSwitchTargets[0].Stage)
	}

	// 4 days later (session 3) -> mastered!
	clock = clock.Add(4 * 24 * time.Hour)
	if got := st.DetectAutonomousRecall("en", "The ship reached Tokyo port.", "sess_3"); len(got) != 1 {
		t.Fatalf("expected mastery recall in sess_3")
	}
	if st.Snapshot().CodeSwitchTargets[0].Stage != "mastered" {
		t.Fatalf("expected mastered after 3 spaced sessions, got %s", st.Snapshot().CodeSwitchTargets[0].Stage)
	}
}

func TestIncrementalListeningQuizAndPersistentLegacyConfirm(t *testing.T) {
	dir := t.TempDir()
	st, err := NewStore(dir)
	if err != nil {
		t.Fatal(err)
	}

	// 1. Incremental blind listening within same quizId: Q1 save -> Q2 save MUST total 2!
	if !st.RecordListeningDrill("quiz_inc_1", 1, 1) {
		t.Fatalf("expected Q1 save to succeed")
	}
	if st.RecordListeningDrill("quiz_inc_1", 1, 1) {
		t.Fatalf("duplicate Q1 save without new questions MUST return false")
	}
	if !st.RecordListeningDrill("quiz_inc_1", 2, 2) {
		t.Fatalf("expected incremental Q2 save on same quizId to succeed!")
	}
	ds := st.Snapshot().DrillStats
	if ds.ListeningTotal != 2 || ds.ListeningRight != 2 || ds.TotalListeningSessions != 1 {
		t.Fatalf("expected ListeningTotal=2, ListeningRight=2, Sessions=1, got %+v", ds)
	}

	// 2. Legacy L3 record without LastEvalID confirmed by user MUST survive restart!
	st.RecordPronunciationObservation("en", "英语重音节拍", "photography", "legacy tip", "L3", "", true)
	// Simulate restart #1: unreviewed legacy record without LastEvalID gets flagged SuspectLegacy=true
	st2, err := NewStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	sk := st2.Snapshot().PronunciationSkills[0]
	if !sk.SuspectLegacy {
		t.Fatalf("expected unreviewed legacy L3 record without evalID to be flagged SuspectLegacy on load")
	}
	if !st2.ReviewLegacySkill(sk.ID, "confirm") {
		t.Fatalf("expected ReviewLegacySkill confirm to succeed")
	}
	// Simulate restart #2: confirmed record MUST remain SuspectLegacy=false!
	st3, err := NewStore(dir)
	if err != nil {
		t.Fatal(err)
	}
	skAfter := st3.Snapshot().PronunciationSkills[0]
	if skAfter.SuspectLegacy || !skAfter.LegacyReviewed {
		t.Fatalf("confirmed legacy record reverted to SuspectLegacy after restart: %+v", skAfter)
	}

	// 3. Unreviewed legacy error MUST NOT revive into mentor memory when practicing same skill cleanly!
	dir2 := t.TempDir()
	stL1, _ := NewStore(dir2)
	stL1.RecordPronunciationObservation("ja", "日语长短音拍长", "おばあさん", "old alpha bug", "L3", "", true)
	stL2, _ := NewStore(dir2) // reload -> flagged SuspectLegacy=true
	if !stL2.Snapshot().PronunciationSkills[0].SuspectLegacy {
		t.Fatalf("expected legacy item to be SuspectLegacy on load")
	}
	stL2.RecordVerifiedSpeakingDrill("ja", "日语长短音拍长", "おばあさん", "eval_clean_1", "clear")
	if mem := stL2.BuildCompactMemoryPrompt("ja"); mem != "" {
		t.Fatalf("unreviewed legacy error leaked back into mentor memory after clean practice: %s", mem)
	}
}

