package com.scsonic.ideogram.example;

import android.app.Activity;
import android.content.Intent;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.net.Uri;
import android.os.Bundle;
import android.text.Editable;
import android.text.TextWatcher;
import android.view.View;
import android.widget.AdapterView;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.ProgressBar;
import android.widget.Spinner;
import android.widget.TextView;

import com.scsonic.ideogram.IdeogramEngine;
import com.scsonic.ideogram.ModelDownloader;

import java.io.File;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {

    private static final int REQ_PICK_IMAGE = 1001;

    private static final String[] SIZE_LABELS = {
        "256x256 (Fast)", "320x320 (Default)", "512x512 (Standard)",
        "640x480 (4:3)", "768x512 (3:2)", "960x544 (16:9)",
        "768x1344 (9:16 HD)", "1024x1024 (1 MP)", "1088x1920 (2K Portrait)"
    };
    private static final int[][] SIZES = {
        {256, 256}, {320, 320}, {512, 512},
        {640, 480}, {768, 512}, {960, 544},
        {768, 1344}, {1024, 1024}, {1088, 1920}
    };

    private TextView tvEnv, tvModelStatus, tvEstimate, tvStatus;
    private Spinner spBackend, spTextEncoder, spSize;
    private CheckBox cbW4A8, cbDlCore, cbDlTe4B, cbDlTe8B;
    private EditText etPrompt, etSteps, etSeed;
    private Button btnBenchmark, btnDownload, btnPickRef, btnGenerate;
    private ProgressBar progressBar;
    private ImageView ivOutput;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final List<IdeogramEngine.Backend> availableBackends = new ArrayList<>();
    private IdeogramEngine.BenchmarkStats benchStats = new IdeogramEngine.BenchmarkStats();
    private IdeogramEngine engine;
    private IdeogramEngine.Backend loadedBackend = null;
    private IdeogramEngine.TextEncoder loadedTe = null;
    private Bitmap refBitmap = null;

    private File getModelDir() {
        return new File(getExternalFilesDir(null), "ideogram");
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_main);

        tvEnv = findViewById(R.id.tvEnv);
        tvModelStatus = findViewById(R.id.tvModelStatus);
        tvEstimate = findViewById(R.id.tvEstimate);
        tvStatus = findViewById(R.id.tvStatus);
        spBackend = findViewById(R.id.spBackend);
        spTextEncoder = findViewById(R.id.spTextEncoder);
        spSize = findViewById(R.id.spSize);
        cbW4A8 = findViewById(R.id.cbW4A8);
        cbDlCore = findViewById(R.id.cbDlCore);
        cbDlTe4B = findViewById(R.id.cbDlTe4B);
        cbDlTe8B = findViewById(R.id.cbDlTe8B);
        etPrompt = findViewById(R.id.etPrompt);
        etSteps = findViewById(R.id.etSteps);
        etSeed = findViewById(R.id.etSeed);
        btnBenchmark = findViewById(R.id.btnBenchmark);
        btnDownload = findViewById(R.id.btnDownload);
        btnPickRef = findViewById(R.id.btnPickRef);
        btnGenerate = findViewById(R.id.btnGenerate);
        progressBar = findViewById(R.id.progressBar);
        ivOutput = findViewById(R.id.ivOutput);

        String[] teLabels = new String[IdeogramEngine.TextEncoder.values().length];
        for (int i = 0; i < teLabels.length; i++) {
            teLabels[i] = IdeogramEngine.TextEncoder.values()[i].label;
        }
        spTextEncoder.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, teLabels));
        spSize.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, SIZE_LABELS));
        spSize.setSelection(1); // 320x320 default

        // Dynamic hardware probe: hides NPU if absent so non-NPU phones never try to load QNN
        refreshModelStatus();
        executor.execute(() -> {
            IdeogramEngine.DeviceCapabilities caps = IdeogramEngine.probeCapabilities(getApplicationInfo().nativeLibraryDir);
            runOnUiThread(() -> {
                tvEnv.setText(caps.summary);
                availableBackends.clear();
                List<String> labels = new ArrayList<>();
                availableBackends.add(IdeogramEngine.Backend.AUTO);
                labels.add(IdeogramEngine.Backend.AUTO.label);
                if (caps.hasNpu || caps.hasOpenCL) {
                    availableBackends.add(IdeogramEngine.Backend.HYBRID);
                    labels.add(caps.hasNpu ? "Hybrid (NPU+GPU+CPU)" : "Hybrid (GPU+CPU)");
                }
                if (caps.hasOpenCL) {
                    availableBackends.add(IdeogramEngine.Backend.OPENCL);
                    labels.add(IdeogramEngine.Backend.OPENCL.label);
                }
                if (caps.hasVulkan) {
                    availableBackends.add(IdeogramEngine.Backend.VULKAN);
                    labels.add(caps.hasVulkanSdot ? "Vulkan 1.3 (W4A8 dp4a)" : "Vulkan Compute");
                }
                if (caps.hasNpu) {
                    availableBackends.add(IdeogramEngine.Backend.QNN_NPU);
                    labels.add(IdeogramEngine.Backend.QNN_NPU.label);
                }
                availableBackends.add(IdeogramEngine.Backend.CPU);
                labels.add(IdeogramEngine.Backend.CPU.label);
                spBackend.setAdapter(new ArrayAdapter<>(this, android.R.layout.simple_spinner_dropdown_item, labels));
                selectBackendInSpinner(caps.recommended);
                if (caps.hasNpu) {
                    benchStats.npuGflops = 1936.0;
                    benchStats.hybridGflops = 1710.0;
                }
                benchStats.recommended = caps.recommended;
                updateTimeEstimate();
            });
        });

        AdapterView.OnItemSelectedListener estSpinnerListener = new AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(AdapterView<?> p, View v, int pos, long id) { updateTimeEstimate(); }
            @Override public void onNothingSelected(AdapterView<?> p) {}
        };
        spBackend.setOnItemSelectedListener(estSpinnerListener);
        spTextEncoder.setOnItemSelectedListener(estSpinnerListener);
        spSize.setOnItemSelectedListener(estSpinnerListener);
        cbW4A8.setOnCheckedChangeListener((b, c) -> updateTimeEstimate());
        TextWatcher estWatcher = new TextWatcher() {
            @Override public void beforeTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void onTextChanged(CharSequence s, int a, int b, int c) {}
            @Override public void afterTextChanged(Editable s) { updateTimeEstimate(); }
        };
        etSteps.addTextChangedListener(estWatcher);
        etPrompt.addTextChangedListener(estWatcher);

        btnBenchmark.setOnClickListener(v -> runBenchmark());
        btnDownload.setOnClickListener(v -> downloadModels());
        btnPickRef.setOnClickListener(v -> {
            if (refBitmap != null) {
                refBitmap = null;
                btnPickRef.setText("Pick Ref (I2I)");
                tvStatus.setText("Cleared reference image (T2I mode)");
                updateTimeEstimate();
            } else {
                Intent i = new Intent(Intent.ACTION_GET_CONTENT);
                i.setType("image/*");
                startActivityForResult(i, REQ_PICK_IMAGE);
            }
        });
        btnGenerate.setOnClickListener(v -> generateImage());
        updateTimeEstimate();
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_IMAGE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            try (InputStream in = getContentResolver().openInputStream(data.getData())) {
                refBitmap = BitmapFactory.decodeStream(in);
                if (refBitmap != null) {
                    btnPickRef.setText("Clear Ref (" + refBitmap.getWidth() + "x" + refBitmap.getHeight() + ")");
                    ivOutput.setImageBitmap(refBitmap);
                    updateTimeEstimate();
                }
            } catch (Exception e) {
                tvStatus.setText("Failed to load reference image: " + e.getMessage());
            }
        }
    }

    private void refreshModelStatus() {
        File dir = getModelDir();
        String s = "Core(DiT+VAE): " + (IdeogramEngine.hasCoreModels(dir) ? "Ready" : "Missing")
                + " | TE 4B: " + (IdeogramEngine.hasTe4B(dir) ? "Ready" : "Missing")
                + " | TE 8B: " + (IdeogramEngine.hasTe8B(dir) ? "Ready" : "Missing");
        tvModelStatus.setText(s);
    }

    private void setBusy(boolean busy) {
        btnBenchmark.setEnabled(!busy);
        btnDownload.setEnabled(!busy);
        btnGenerate.setEnabled(!busy);
    }

    private void selectBackendInSpinner(IdeogramEngine.Backend target) {
        for (int i = 0; i < availableBackends.size(); i++) {
            if (availableBackends.get(i) == target) {
                spBackend.setSelection(i);
                return;
            }
        }
    }

    private void updateTimeEstimate() {
        if (tvEstimate == null) return;
        int szIdx = Math.max(0, Math.min(spSize.getSelectedItemPosition(), SIZES.length - 1));
        int[] wh = SIZES[szIdx];
        int steps = 2;
        try { steps = Math.max(1, Integer.parseInt(etSteps.getText().toString().trim())); } catch (Exception ignored) {}
        IdeogramEngine.Backend backend = availableBackends.isEmpty()
                ? IdeogramEngine.Backend.AUTO
                : availableBackends.get(Math.max(0, Math.min(spBackend.getSelectedItemPosition(), availableBackends.size() - 1)));
        IdeogramEngine.TextEncoder teMode = IdeogramEngine.TextEncoder.values()[
                Math.max(0, Math.min(spTextEncoder.getSelectedItemPosition(), IdeogramEngine.TextEncoder.values().length - 1))];
        File dir = getModelDir();
        boolean useTaef2 = new File(dir, "taef2-fp16.asft").exists() || !new File(dir, "flux2-vae-fp16.asft").exists();
        int promptChars = etPrompt != null ? etPrompt.getText().length() : 80;

        IdeogramEngine.TimeEstimate est = IdeogramEngine.estimateGenerationTime(
                benchStats, backend, cbW4A8.isChecked(), teMode,
                wh[0], wh[1], steps, promptChars, refBitmap != null, useTaef2);
        tvEstimate.setText(est.formatSummary());
    }

    private void runBenchmark() {
        setBusy(true);
        tvStatus.setText("Running quick multi-backend benchmark (CPU / OpenCL / Vulkan / NPU)...");
        executor.execute(() -> {
            String report = IdeogramEngine.runBenchmark(getApplicationInfo().nativeLibraryDir);
            IdeogramEngine.BenchmarkStats parsed = IdeogramEngine.parseBenchmarkStats(report);
            runOnUiThread(() -> {
                benchStats = parsed;
                tvStatus.setText(report);
                if (parsed.recommended != IdeogramEngine.Backend.AUTO) {
                    selectBackendInSpinner(parsed.recommended);
                }
                updateTimeEstimate();
                setBusy(false);
            });
        });
    }

    private void downloadModels() {
        boolean dlCore = cbDlCore.isChecked();
        boolean dl4B = cbDlTe4B.isChecked();
        boolean dl8B = cbDlTe8B.isChecked();
        if (!dlCore && !dl4B && !dl8B) {
            tvStatus.setText("Select at least one model package to download.");
            return;
        }
        setBusy(true);
        progressBar.setProgress(0);
        executor.execute(() -> {
            try {
                new ModelDownloader().downloadSelected(getModelDir(), dlCore, dl4B, dl8B, (file, done, total) -> runOnUiThread(() -> {
                    int pct = total > 0 ? (int) ((done * 100L) / total) : 0;
                    progressBar.setProgress(pct);
                    tvStatus.setText(String.format("Downloading %s: %.1f / %.1f MiB (%d%%)",
                            file, done / 1048576.0, total / 1048576.0, pct));
                }));
                runOnUiThread(() -> {
                    refreshModelStatus();
                    tvStatus.setText("Selected ASFT models downloaded!");
                    setBusy(false);
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    tvStatus.setText("Download failed: " + e.getMessage());
                    setBusy(false);
                });
            }
        });
    }

    private void generateImage() {
        IdeogramEngine.TextEncoder teMode = IdeogramEngine.TextEncoder.values()[spTextEncoder.getSelectedItemPosition()];
        List<String> missing = IdeogramEngine.missingModelFiles(getModelDir(), teMode);
        if (!missing.isEmpty()) {
            tvStatus.setText("Please download missing models first: " + missing);
            return;
        }
        String prompt = etPrompt.getText().toString().trim();
        int[] wh = SIZES[spSize.getSelectedItemPosition()];
        int steps = 2;
        long seed = 42;
        try { steps = Math.max(1, Integer.parseInt(etSteps.getText().toString().trim())); } catch (Exception ignored) {}
        try { seed = Long.parseLong(etSeed.getText().toString().trim()); } catch (Exception ignored) {}
        IdeogramEngine.Backend backend = availableBackends.isEmpty()
                ? IdeogramEngine.Backend.AUTO
                : availableBackends.get(Math.min(spBackend.getSelectedItemPosition(), availableBackends.size() - 1));
        boolean w4a8 = cbW4A8.isChecked();

        setBusy(true);
        progressBar.setProgress(0);
        tvStatus.setText("Initializing " + backend.label + " (" + teMode.label + ")...");

        int finalSteps = steps;
        long finalSeed = seed;
        executor.execute(() -> {
            try {
                if (engine == null || loadedBackend != backend || loadedTe != teMode) {
                    if (engine != null) engine.close();
                    IdeogramEngine.Options opts = new IdeogramEngine.Options();
                    opts.backend = backend;
                    opts.textEncoder = teMode;
                    opts.vulkanW4A8 = w4a8;
                    opts.qnnLibDir = getApplicationInfo().nativeLibraryDir;
                    engine = new IdeogramEngine(getModelDir(), opts);
                    loadedBackend = backend;
                    loadedTe = teMode;
                }
                File outPng = new File(getExternalFilesDir(null), "out_" + System.currentTimeMillis() + ".png");
                IdeogramEngine.Result res = (refBitmap != null)
                        ? engine.edit(prompt, refBitmap, wh[0], wh[1], finalSteps, finalSeed, outPng,
                                (pct, st) -> runOnUiThread(() -> {
                                    progressBar.setProgress(pct);
                                    tvStatus.setText(pct + "% · " + st);
                                }))
                        : engine.generate(prompt, wh[0], wh[1], finalSteps, finalSeed, outPng,
                                (pct, st) -> runOnUiThread(() -> {
                                    progressBar.setProgress(pct);
                                    tvStatus.setText(pct + "% · " + st);
                                }));
                runOnUiThread(() -> {
                    ivOutput.setImageBitmap(res.bitmap);
                    tvStatus.setText(res.summary + "\nSaved: " + res.pngFile.getAbsolutePath());
                    setBusy(false);
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    tvStatus.setText("Error: " + e.getMessage());
                    setBusy(false);
                });
            }
        });
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (engine != null) engine.close();
        executor.shutdownNow();
    }
}
