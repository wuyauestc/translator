//go:build !darwin && !windows

package platform

import (
	"net/http"
	"net/url"
	"os"
	"strings"
)

func DetectSystemProxy() string {
	for _, k := range []string{"HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"} {
		if v := strings.TrimSpace(os.Getenv(k)); v != "" {
			return v
		}
	}
	return ""
}

func ProxyFunc(getCustomProxy func() string) func(*http.Request) (*url.URL, error) {
	return func(req *http.Request) (*url.URL, error) {
		if getCustomProxy != nil {
			s := strings.TrimSpace(getCustomProxy())
			if s != "" {
				if !strings.Contains(s, "://") {
					s = "http://" + s
				}
				if u, err := url.Parse(s); err == nil && u.Host != "" {
					return u, nil
				}
			}
		}
		return http.ProxyFromEnvironment(req)
	}
}
