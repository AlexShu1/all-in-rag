package com.guazi.overseas.rag.demo;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.time.Duration;
import java.util.stream.Stream;

/**
 * 业务中台调用问答服务的最小示例：只用 JDK 自带的 HttpClient 逐行读服务端推送事件。
 *
 * <p>第一版不必上 WebFlux，同步线程里逐行读就够；并发上来之后再换成响应式客户端或虚拟线程。
 * 用法：java com.guazi.overseas.rag.demo.SseChatClient http://127.0.0.1:8000 '{"question":"轮胎还剩多少毫米？"}'
 */
public final class SseChatClient {
    private static final Duration CONNECT_TIMEOUT = Duration.ofSeconds(5);
    private static final Duration REQUEST_TIMEOUT = Duration.ofSeconds(120);
    private static final String EVENT_PREFIX = "event: ";
    private static final String DATA_PREFIX = "data: ";
    private static final int EXIT_FAILURE = 1;
    private static final int ARGS_BASE_URL = 0;
    private static final int ARGS_REQUEST_BODY = 1;
    private static final int REQUIRED_ARGS = 2;

    private SseChatClient() {
    }

    public static void main(String[] args) {
        if (args.length != REQUIRED_ARGS) {
            System.err.println("参数：服务地址 请求体 JSON");
            System.exit(EXIT_FAILURE);
        }
        // 明文 HTTP 下 HttpClient 默认带 Upgrade: h2c 头尝试升级到 HTTP/2，uvicorn 会把它当成升级请求，读不到请求体并返回 422
        HttpClient client = HttpClient.newBuilder().version(HttpClient.Version.HTTP_1_1)
                .connectTimeout(CONNECT_TIMEOUT).build();
        HttpRequest request = HttpRequest.newBuilder(URI.create(args[ARGS_BASE_URL] + "/chat/stream"))
                .timeout(REQUEST_TIMEOUT)
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(args[ARGS_REQUEST_BODY]))
                .build();
        long startedAt = System.nanoTime();
        try {
            HttpResponse<Stream<String>> response = client.send(request, HttpResponse.BodyHandlers.ofLines());
            try (Stream<String> lines = response.body()) {
                lines.forEach(line -> printEvent(line, elapsedMillis(startedAt)));
            }
        } catch (IOException exception) {
            System.err.println("调用问答服务失败：" + exception.getMessage());
            System.exit(EXIT_FAILURE);
        } catch (InterruptedException exception) {
            Thread.currentThread().interrupt();
            System.err.println("调用问答服务被中断");
            System.exit(EXIT_FAILURE);
        }
    }

    private static void printEvent(String line, long elapsedMillis) {
        if (line.startsWith(EVENT_PREFIX)) {
            System.out.println("事件 " + line.substring(EVENT_PREFIX.length()) + "，第 " + elapsedMillis + " 毫秒");
        } else if (line.startsWith(DATA_PREFIX)) {
            System.out.println("数据 " + line.substring(DATA_PREFIX.length()));
        }
    }

    private static long elapsedMillis(long startedAt) {
        return (System.nanoTime() - startedAt) / 1_000_000;
    }
}
