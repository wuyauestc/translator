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
