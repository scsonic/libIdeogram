package com.scsonic.ideogram;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Resumable HuggingFace model downloader for evankuo/ASFT (Ideogram/ directory).
 * Supports selective downloads: Core (DiT + VAE + Tokenizer), Text Encoder 4B (+ 13-tap projector), and Text Encoder 8B.
 */
public class ModelDownloader {

    public static final String BASE_URL = "https://huggingface.co/evankuo/ASFT/resolve/main/Ideogram/";

    public interface Listener {
        void onFileProgress(String filename, long downloadedBytes, long totalBytes);
    }

    public void downloadSelected(File modelDir, boolean includeCore, boolean includeTe4B, boolean includeTe8B,
                                 Listener listener) throws IOException {
        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw new IOException("Cannot create model directory: " + modelDir);
        }
        List<String> files = new ArrayList<>();
        if (includeCore) Collections.addAll(files, IdeogramEngine.CORE_FILES);
        if (includeTe4B) Collections.addAll(files, IdeogramEngine.TE_4B_FILES);
        if (includeTe8B) Collections.addAll(files, IdeogramEngine.TE_8B_FILES);
        for (String name : files) {
            downloadFile(name, new File(modelDir, name), listener);
        }
    }

    public void downloadAll(File modelDir, Listener listener) throws IOException {
        downloadSelected(modelDir, true, true, false, listener);
    }

    private void downloadFile(String name, File target, Listener listener) throws IOException {
        File part = new File(target.getParentFile(), name + ".part");
        if (target.exists() && target.length() > 0 && !part.exists()) {
            if (listener != null) listener.onFileProgress(name, target.length(), target.length());
            return;
        }
        long existing = part.exists() ? part.length() : 0;

        HttpURLConnection conn = (HttpURLConnection) new URL(BASE_URL + name).openConnection();
        conn.setInstanceFollowRedirects(true);
        conn.setConnectTimeout(20000);
        conn.setReadTimeout(60000);
        if (existing > 0) {
            conn.setRequestProperty("Range", "bytes=" + existing + "-");
        }
        int code = conn.getResponseCode();
        boolean append = (code == HttpURLConnection.HTTP_PARTIAL);
        if (!append && code != HttpURLConnection.HTTP_OK) {
            conn.disconnect();
            throw new IOException("HTTP " + code + " downloading " + name);
        }
        long contentLen = conn.getContentLengthLong();
        long total = append ? (existing + contentLen) : contentLen;
        long done = append ? existing : 0;

        try (InputStream in = conn.getInputStream();
             FileOutputStream out = new FileOutputStream(part, append)) {
            byte[] buf = new byte[262144];
            int n;
            long lastNotify = 0;
            while ((n = in.read(buf)) > 0) {
                out.write(buf, 0, n);
                done += n;
                long now = System.currentTimeMillis();
                if (listener != null && (now - lastNotify > 250 || done == total)) {
                    listener.onFileProgress(name, done, total);
                    lastNotify = now;
                }
            }
        } finally {
            conn.disconnect();
        }
        if (target.exists()) target.delete();
        if (!part.renameTo(target)) {
            throw new IOException("Failed to rename " + part + " to " + target);
        }
    }
}
