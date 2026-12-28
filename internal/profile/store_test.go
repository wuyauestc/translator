package profile

import "testing"

func TestEvidenceGatedProfileAndSpacedRetrieval(t *testing.T) {
	st, err := NewStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}

	// L0/L1 observations MUST be ignored and never pollute pronunciation profile!
	st.RecordPronunciationObservation("en", "重音", "library", "fake tip", "L0", true)
	st.RecordPronunciationObservation("en", "辅音", "think", "fake tip", "L1", true)
	if len(st.Snapshot().PronunciationSkills) != 0 {
		t.Fatalf("expected L0/L1 observations to be rejected, got %+v", st.Snapshot().PronunciationSkills)
	}

	// L3 acoustic observation IS stored and enters compact mentor memory for en, NOT ja!
	st.RecordPronunciationObservation("en", "咬舌音 /θ/", "think", "舌尖轻触上齿缘", "L3", true)
	memEn := st.BuildCompactMemoryPrompt("en")
	memJa := st.BuildCompactMemoryPrompt("ja")
	if memEn == "" {
		t.Fatalf("expected L3 en skill in en compact memory")
	}
	if memJa != "" {
		t.Fatalf("expected en skill NOT to leak into ja memory, got: %s", memJa)
	}

	// Code-switch bridge -> reformulated -> autonomous recall -> mastered
	st.RecordCodeSwitch("en", "那个图书馆", "the library", "/ðə ˈlaɪ.brer.i/", "图书馆")
	st.MarkReformulated("en", "the library")
	recalled := st.DetectAutonomousRecall("en", "I went to the library again today.")
	if len(recalled) != 1 || recalled[0] != "the library" {
		t.Fatalf("expected autonomous recall of 'the library', got %v", recalled)
	}
}
