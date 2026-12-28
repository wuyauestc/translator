package main

import (
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os/exec"
	"runtime"
	"time"

	"echotalk/internal/coach"
	"echotalk/internal/config"
	"echotalk/internal/live"
	"echotalk/internal/platform"
	"echotalk/internal/profile"
	"echotalk/internal/reflection"
	"echotalk/internal/server"
	"echotalk/internal/vocab"
)

func main() {
	port := flag.Int("port", 3890, "local HTTP port")
	noOpen := flag.Bool("no-open", false, "do not auto-open browser")
	flag.Parse()

	dataDir, err := config.ResolveDataDir()
	if err != nil {
		log.Fatalf("初始化数据目录失败: %v", err)
	}
	cfgStore, err := config.NewStore(dataDir)
	if err != nil {
		log.Fatalf("初始化设置失败: %v", err)
	}
	vocabStore, err := vocab.NewStore(dataDir)
	if err != nil {
		log.Fatalf("初始化生词本失败: %v", err)
	}
	reflectionStore, err := reflection.NewStore(dataDir)
	if err != nil {
		log.Fatalf("初始化修行档案失败: %v", err)
	}
	profileStore, err := profile.NewStore(dataDir)
	if err != nil {
		log.Fatalf("初始化结构化学习档案失败: %v", err)
	}

	httpClient := &http.Client{
		Timeout: 65 * time.Second,
		Transport: &http.Transport{
			Proxy:                 platform.ProxyFunc(func() string { return cfgStore.Get().ProxyURL }),
			MaxIdleConns:          32,
			IdleConnTimeout:       60 * time.Second,
			TLSHandshakeTimeout:   10 * time.Second,
			ResponseHeaderTimeout: 60 * time.Second,
		},
	}

	analyzer := coach.NewAnalyzer(httpClient)
	tts := coach.NewTTSService(httpClient)
	liveRelay := live.NewRelay(cfgStore, func() string {
		if m := profileStore.BuildCompactMemoryPrompt(cfgStore.Get().TargetLang); m != "" {
			return m
		}
		return reflectionStore.BuildMemoryPrompt(1)
	})
	srv := server.New(cfgStore, vocabStore, reflectionStore, profileStore, analyzer, tts, liveRelay)

	addr := fmt.Sprintf("127.0.0.1:%d", *port)
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		ln, err = net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			log.Fatalf("启动服务失败: %v", err)
		}
	}
	actualPort := ln.Addr().(*net.TCPAddr).Port
	targetURL := fmt.Sprintf("http://127.0.0.1:%d/", actualPort)
	fmt.Printf("EchoTalk 回声语伴 running at %s\n", targetURL)

	if !*noOpen {
		go func() {
			time.Sleep(250 * time.Millisecond)
			switch runtime.GOOS {
			case "darwin":
				_ = exec.Command("open", targetURL).Start()
			case "windows":
				_ = exec.Command("rundll32", "url.dll,FileProtocolHandler", targetURL).Start()
			}
		}()
	}

	httpSrv := &http.Server{
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 10 * time.Second,
	}
	log.Fatal(httpSrv.Serve(ln))
}
