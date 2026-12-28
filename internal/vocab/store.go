package vocab

import (
	"bytes"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

type Entry struct {
	ID                 string `json:"id"`
	Word               string `json:"word"`
	Normalized         string `json:"normalized"`
	Lang               string `json:"lang"` // en | ja
	Reading            string `json:"reading"`
	Phonetic           string `json:"phonetic"`
	Translation        string `json:"translation"`
	ContextSentence    string `json:"contextSentence"`
	ContextTranslation string `json:"contextTranslation"`
	PronunciationTip   string `json:"pronunciationTip"`
	Mastered           bool   `json:"mastered"`
	CreatedAt          int64  `json:"createdAt"`
	UpdatedAt          int64  `json:"updatedAt"`
}

type Store struct {
	mu      sync.RWMutex
	path    string
	entries []Entry
}

func NormalizeKey(word string) string {
	return strings.ToLower(strings.Join(strings.Fields(strings.TrimSpace(word)), " "))
}

func NewStore(dataDir string) (*Store, error) {
	if err := os.MkdirAll(dataDir, 0o755); err != nil {
		return nil, err
	}
	s := &Store{
		path:    filepath.Join(dataDir, "vocab.json"),
		entries: []Entry{},
	}
	_ = s.load()
	return s, nil
}

func (s *Store) load() error {
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return err
	}
	var list []Entry
	if err := json.Unmarshal(raw, &list); err != nil {
		return err
	}
	sort.Slice(list, func(i, j int) bool { return list[i].CreatedAt > list[j].CreatedAt })
	s.entries = list
	return nil
}

func (s *Store) persistLocked() error {
	raw, err := json.MarshalIndent(s.entries, "", "  ")
	if err != nil {
		return err
	}
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, raw, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, s.path)
}

func (s *Store) List() []Entry {
	s.mu.RLock()
	defer s.mu.RUnlock()
	out := make([]Entry, len(s.entries))
	copy(out, s.entries)
	return out
}

func (s *Store) Save(in Entry) (Entry, bool, error) {
	word := strings.TrimSpace(in.Word)
	if word == "" {
		return Entry{}, false, errors.New("词汇不能为空")
	}
	key := NormalizeKey(word)
	now := time.Now().UnixMilli()
	lang := in.Lang
	if lang == "" {
		lang = inferLang(word)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	for i := range s.entries {
		if s.entries[i].Normalized == key {
			cur := s.entries[i]
			cur.Word = word
			cur.Lang = lang
			if in.Reading != "" {
				cur.Reading = strings.TrimSpace(in.Reading)
			}
			if in.Phonetic != "" {
				cur.Phonetic = strings.TrimSpace(in.Phonetic)
			}
			if in.Translation != "" {
				cur.Translation = strings.TrimSpace(in.Translation)
			}
			if in.ContextSentence != "" {
				cur.ContextSentence = strings.TrimSpace(in.ContextSentence)
			}
			if in.ContextTranslation != "" {
				cur.ContextTranslation = strings.TrimSpace(in.ContextTranslation)
			}
			if in.PronunciationTip != "" {
				cur.PronunciationTip = strings.TrimSpace(in.PronunciationTip)
			}
			cur.UpdatedAt = now
			s.entries = append([]Entry{cur}, append(s.entries[:i], s.entries[i+1:]...)...)
			if err := s.persistLocked(); err != nil {
				return Entry{}, true, err
			}
			return cur, true, nil
		}
	}

	created := Entry{
		ID:                 fmt.Sprintf("et_%d_%d", now, len(s.entries)+1),
		Word:               word,
		Normalized:         key,
		Lang:               lang,
		Reading:            strings.TrimSpace(in.Reading),
		Phonetic:           strings.TrimSpace(in.Phonetic),
		Translation:        strings.TrimSpace(in.Translation),
		ContextSentence:    strings.TrimSpace(in.ContextSentence),
		ContextTranslation: strings.TrimSpace(in.ContextTranslation),
		PronunciationTip:   strings.TrimSpace(in.PronunciationTip),
		Mastered:           in.Mastered,
		CreatedAt:          now,
		UpdatedAt:          now,
	}
	s.entries = append([]Entry{created}, s.entries...)
	if err := s.persistLocked(); err != nil {
		return Entry{}, false, err
	}
	return created, false, nil
}

func (s *Store) ToggleMastered(id string, mastered bool) (Entry, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.entries {
		if s.entries[i].ID == id {
			s.entries[i].Mastered = mastered
			s.entries[i].UpdatedAt = time.Now().UnixMilli()
			cp := s.entries[i]
			return cp, s.persistLocked()
		}
	}
	return Entry{}, errors.New("未找到词条")
}

func (s *Store) Delete(idOrWord string) (bool, error) {
	key := NormalizeKey(idOrWord)
	s.mu.Lock()
	defer s.mu.Unlock()
	next := make([]Entry, 0, len(s.entries))
	removed := false
	for _, e := range s.entries {
		if e.ID == idOrWord || e.Normalized == key {
			removed = true
			continue
		}
		next = append(next, e)
	}
	if removed {
		s.entries = next
		return true, s.persistLocked()
	}
	return false, nil
}

func inferLang(word string) string {
	for _, r := range word {
		if (r >= 0x3040 && r <= 0x30FF) || (r >= 0x4E00 && r <= 0x9FFF) {
			return "ja"
		}
	}
	return "en"
}

func ExportCSV(entries []Entry) ([]byte, error) {
	var buf bytes.Buffer
	buf.Write([]byte{0xEF, 0xBB, 0xBF})
	w := csv.NewWriter(&buf)
	_ = w.Write([]string{"词汇/表达", "语种", "假名读音", "音标/罗马音", "中文释义", "发音提示", "对话原句", "原句译文", "状态"})
	for _, e := range entries {
		st := "学习中"
		if e.Mastered {
			st = "已掌握"
		}
		_ = w.Write([]string{e.Word, e.Lang, e.Reading, e.Phonetic, e.Translation, e.PronunciationTip, e.ContextSentence, e.ContextTranslation, st})
	}
	w.Flush()
	return buf.Bytes(), w.Error()
}

func ExportMarkdown(entries []Entry) string {
	var b strings.Builder
	b.WriteString("# EchoTalk 英日口语生词本\n\n")
	b.WriteString(fmt.Sprintf("> 共 %d 条 · 导出时间 %s\n\n", len(entries), time.Now().Format("2006-01-02 15:04")))
	for _, e := range entries {
		flag := "🇬🇧"
		if e.Lang == "ja" {
			flag = "🇯🇵"
		}
		b.WriteString(fmt.Sprintf("## %s %s", flag, e.Word))
		if e.Reading != "" && e.Reading != e.Word {
			b.WriteString(fmt.Sprintf(" 【%s】", e.Reading))
		}
		if e.Phonetic != "" {
			b.WriteString(fmt.Sprintf(" `%s`", e.Phonetic))
		}
		b.WriteString("\n\n")
		b.WriteString(fmt.Sprintf("- **释义**：%s\n", e.Translation))
		if e.PronunciationTip != "" {
			b.WriteString(fmt.Sprintf("- **发音要点**：%s\n", e.PronunciationTip))
		}
		if e.ContextSentence != "" {
			b.WriteString(fmt.Sprintf("- **原句**：%s\n", e.ContextSentence))
		}
		if e.ContextTranslation != "" {
			b.WriteString(fmt.Sprintf("- **句译**：%s\n", e.ContextTranslation))
		}
		b.WriteString("\n")
	}
	return b.String()
}
