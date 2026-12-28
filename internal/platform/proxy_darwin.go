//go:build darwin

package platform

import (
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"strings"
	"sync"
	"time"
)

var (
	macProxyMu   sync.Mutex
	macProxyAt   time.Time
	macHTTPProxy string
	macSOCKS     string
)

func readMacSystemProxy() (httpProxy, socksProxy string) {
	macProxyMu.Lock()
	defer macProxyMu.Unlock()
	if time.Since(macProxyAt) < 3*time.Second {
		return macHTTPProxy, macSOCKS
	}
	macProxyAt = time.Now()
	macHTTPProxy = ""
	macSOCKS = ""

	out, err := exec.Command("scutil", "--proxy").Output()
	if err != nil {
		return "", ""
	}
	kv := map[string]string{}
	for _, line := range strings.Split(string(out), "\n") {
		parts := strings.SplitN(line, ":", 2)
		if len(parts) != 2 {
			continue
		}
		kv[strings.TrimSpace(parts[0])] = strings.TrimSpace(parts[1])
	}
	if kv["HTTPSEnable"] == "1" && kv["HTTPSProxy"] != "" && kv["HTTPSPort"] != "" {
		macHTTPProxy = "http://" + kv["HTTPSProxy"] + ":" + kv["HTTPSPort"]
	} else if kv["HTTPEnable"] == "1" && kv["HTTPProxy"] != "" && kv["HTTPPort"] != "" {
		macHTTPProxy = "http://" + kv["HTTPProxy"] + ":" + kv["HTTPPort"]
	}
	if kv["SOCKSEnable"] == "1" && kv["SOCKSProxy"] != "" && kv["SOCKSPort"] != "" {
		macSOCKS = "socks5://" + kv["SOCKSProxy"] + ":" + kv["SOCKSPort"]
	}
	return macHTTPProxy, macSOCKS
}

func normalizeProxyURL(raw string) *url.URL {
	s := strings.TrimSpace(raw)
	if s == "" {
		return nil
	}
	if !strings.Contains(s, "://") {
		s = "http://" + s
	}
	u, err := url.Parse(s)
	if err != nil || u.Host == "" {
		return nil
	}
	return u
}

func DetectSystemProxy() string {
	for _, k := range []string{"HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"} {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	h, s := readMacSystemProxy()
	if h != "" {
		return h
	}
	return s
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
			if u := normalizeProxyURL(getCustomProxy()); u != nil {
				return u, nil
			}
		}
		if envU, err := http.ProxyFromEnvironment(req); err == nil && envU != nil {
			return envU, nil
		}
		h, s := readMacSystemProxy()
		if h != "" {
			return normalizeProxyURL(h), nil
		}
		if s != "" {
			return normalizeProxyURL(s), nil
		}
		return nil, nil
	}
}
