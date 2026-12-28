//go:build windows

package platform

import (
	"net/http"
	"net/url"
	"strings"
	"sync"
	"time"

	"golang.org/x/sys/windows/registry"
)

var (
	winProxyMu  sync.Mutex
	winProxyAt  time.Time
	winProxyRaw string
	winProxyOn  bool
)

func readWindowsProxy() (bool, string) {
	winProxyMu.Lock()
	defer winProxyMu.Unlock()
	if time.Since(winProxyAt) < 3*time.Second {
		return winProxyOn, winProxyRaw
	}
	winProxyAt = time.Now()
	winProxyOn = false
	winProxyRaw = ""

	k, err := registry.OpenKey(registry.CURRENT_USER, `Software\Microsoft\Windows\CurrentVersion\Internet Settings`, registry.QUERY_VALUE)
	if err != nil {
		return false, ""
	}
	defer k.Close()
	en, _, err := k.GetIntegerValue("ProxyEnable")
	if err != nil || en == 0 {
		return false, ""
	}
	srv, _, err := k.GetStringValue("ProxyServer")
	if err != nil || strings.TrimSpace(srv) == "" {
		return false, ""
	}
	winProxyOn = true
	winProxyRaw = strings.TrimSpace(srv)
	return true, winProxyRaw
}

func normalizeProxyURL(raw, defScheme string) *url.URL {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil
	}
	if !strings.Contains(s, "://") {
		s = defScheme + "://" + s
	}
	u, err := url.Parse(s)
	if err != nil || u.Host == "" {
		return nil
	}
	return u
}

func parseWindowsProxy(raw string) *url.URL {
	if strings.Contains(raw, "=") {
		for _, p := range strings.Split(raw, ";") {
			pair := strings.SplitN(strings.TrimSpace(p), "=", 2)
			if len(pair) == 2 && (strings.EqualFold(pair[0], "https") || strings.EqualFold(pair[0], "http")) {
				return normalizeProxyURL(pair[1], "http")
			}
		}
	}
	return normalizeProxyURL(raw, "http")
}

func DetectSystemProxy() string {
	on, srv := readWindowsProxy()
	if !on {
		return ""
	}
	if u := parseWindowsProxy(srv); u != nil {
		return u.String()
	}
	return srv
}

func ProxyFunc(getCustomProxy func() string) func(*http.Request) (*url.URL, error) {
	return func(req *http.Request) (*url.URL, error) {
		if req.URL != nil {
			host := req.URL.Hostname()
			if host == "127.0.0.1" || host == "localhost" || host == "::1" {
				return nil, nil
			}
		}
		if getCustomProxy != nil {
			if u := normalizeProxyURL(getCustomProxy(), "http"); u != nil {
				return u, nil
			}
		}
		if envU, err := http.ProxyFromEnvironment(req); err == nil && envU != nil {
			return envU, nil
		}
		if on, srv := readWindowsProxy(); on {
			return parseWindowsProxy(srv), nil
		}
		return nil, nil
	}
}
