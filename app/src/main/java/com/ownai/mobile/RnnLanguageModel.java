package com.ownai.mobile;

import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;
import java.util.Random;
import java.util.TreeSet;

/**
 * A small character-level recurrent neural language model.
 *
 * This implementation is intentionally self-contained: weights are initialized
 * randomly and learned with backpropagation through time and Adam. It does not
 * load, call, or depend on any pretrained model.
 */
public final class RnnLanguageModel {
    private static final int MAGIC = 0x4F574149; // "OWAI"
    private static final int FORMAT_VERSION = 1;
    private static final int MAX_VOCAB = 512;
    private static final int CHUNK_LENGTH = 48;
    private static final int MAX_TRAINING_CODEPOINTS = 100_000;

    private final int hiddenSize;
    private final int[] vocabulary;
    private final Map<Integer, Integer> tokenIds;
    private final Random random;

    // Parameters: WxH [hidden,vocab], WhH [hidden,hidden], Why [vocab,hidden].
    private final float[] wxh;
    private final float[] whh;
    private final float[] why;
    private final float[] bh;
    private final float[] by;

    // Adam optimizer state, used only while training.
    private final float[] mwxh, vwxh, mwhh, vwhh, mwhy, vwhy, mbh, vbh, mby, vby;
    private long optimizerStep;
    private float lastTrainingLoss = Float.NaN;

    public interface ProgressListener {
        void onEpoch(int epoch, int totalEpochs, float meanLoss);
    }

    private RnnLanguageModel(int[] vocabulary, int hiddenSize, long seed) {
        this.vocabulary = vocabulary.clone();
        this.hiddenSize = hiddenSize;
        this.tokenIds = new HashMap<>();
        for (int i = 0; i < vocabulary.length; i++) {
            tokenIds.put(vocabulary[i], i);
        }
        this.random = new Random(seed);

        int v = vocabulary.length;
        wxh = new float[hiddenSize * v];
        whh = new float[hiddenSize * hiddenSize];
        why = new float[v * hiddenSize];
        bh = new float[hiddenSize];
        by = new float[v];

        mwxh = new float[wxh.length]; vwxh = new float[wxh.length];
        mwhh = new float[whh.length]; vwhh = new float[whh.length];
        mwhy = new float[why.length]; vwhy = new float[why.length];
        mbh = new float[bh.length]; vbh = new float[bh.length];
        mby = new float[by.length]; vby = new float[by.length];

        initializeWeights();
    }

    private void initializeWeights() {
        float inputScale = (float) Math.sqrt(6.0 / (hiddenSize + vocabulary.length));
        float recurrentScale = (float) Math.sqrt(3.0 / hiddenSize);
        float outputScale = (float) Math.sqrt(6.0 / (hiddenSize + vocabulary.length));
        fillUniform(wxh, inputScale);
        fillUniform(whh, recurrentScale);
        fillUniform(why, outputScale);
    }

    private void fillUniform(float[] values, float scale) {
        for (int i = 0; i < values.length; i++) {
            values[i] = (random.nextFloat() * 2f - 1f) * scale;
        }
    }

    public static RnnLanguageModel trainFromScratch(
            String text,
            int epochs,
            int hiddenSize,
            long seed,
            ProgressListener listener
    ) {
        if (text == null) throw new IllegalArgumentException("Training text is missing.");
        int[] codepoints = text.codePoints().toArray();
        if (codepoints.length < 80) {
            throw new IllegalArgumentException("Add at least 80 characters of training text.");
        }
        if (codepoints.length > MAX_TRAINING_CODEPOINTS) {
            throw new IllegalArgumentException("This first mobile version accepts up to 100,000 characters.");
        }
        if (hiddenSize < 8 || hiddenSize > 128) {
            throw new IllegalArgumentException("Hidden size must be between 8 and 128.");
        }
        if (epochs < 1 || epochs > 100) {
            throw new IllegalArgumentException("Epochs must be between 1 and 100.");
        }

        TreeSet<Integer> unique = new TreeSet<>();
        for (int cp : codepoints) unique.add(cp);
        if (unique.size() < 2) {
            throw new IllegalArgumentException("Training text needs at least two different characters.");
        }
        if (unique.size() > MAX_VOCAB) {
            throw new IllegalArgumentException("Training text contains too many different characters (maximum 512).");
        }

        int[] vocab = new int[unique.size()];
        int p = 0;
        for (int cp : unique) vocab[p++] = cp;

        RnnLanguageModel model = new RnnLanguageModel(vocab, hiddenSize, seed);
        int[] sequence = new int[codepoints.length];
        for (int i = 0; i < codepoints.length; i++) {
            Integer id = model.tokenIds.get(codepoints[i]);
            if (id == null) throw new IllegalStateException("Vocabulary construction failed.");
            sequence[i] = id;
        }

        final float beta1 = 0.9f;
        final float beta2 = 0.999f;
        final float epsilon = 1e-8f;
        final float learningRate = 0.004f;

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double epochLoss = 0.0;
            long epochTokens = 0;

            for (int offset = 0; offset < sequence.length - 1; offset += CHUNK_LENGTH) {
                int steps = Math.min(CHUNK_LENGTH, sequence.length - 1 - offset);
                if (steps <= 0) break;

                float[][] states = new float[steps][hiddenSize];
                float[][] previousStates = new float[steps][hiddenSize];
                int[] inputs = new int[steps];
                int[] targets = new int[steps];
                float[] previous = new float[hiddenSize];

                for (int t = 0; t < steps; t++) {
                    System.arraycopy(previous, 0, previousStates[t], 0, hiddenSize);
                    inputs[t] = sequence[offset + t];
                    targets[t] = sequence[offset + t + 1];
                    states[t] = model.forward(inputs[t], previous);
                    previous = states[t];
                }

                float[] gWxh = new float[model.wxh.length];
                float[] gWhh = new float[model.whh.length];
                float[] gWhy = new float[model.why.length];
                float[] gBh = new float[model.bh.length];
                float[] gBy = new float[model.by.length];
                float[] dhFuture = new float[hiddenSize];

                for (int t = steps - 1; t >= 0; t--) {
                    float[] h = states[t];
                    float[] hPrev = previousStates[t];
                    int target = targets[t];

                    float[] probabilities = model.probabilities(h, 1.0f);
                    float chosen = Math.max(probabilities[target], 1e-12f);
                    epochLoss -= Math.log(chosen);
                    epochTokens++;

                    probabilities[target] -= 1f;
                    float[] dh = new float[hiddenSize];

                    for (int k = 0; k < model.vocabulary.length; k++) {
                        float dLogit = probabilities[k];
                        gBy[k] += dLogit;
                        int outputBase = k * hiddenSize;
                        for (int j = 0; j < hiddenSize; j++) {
                            gWhy[outputBase + j] += dLogit * h[j];
                            dh[j] += model.why[outputBase + j] * dLogit;
                        }
                    }

                    float[] dhPrevious = new float[hiddenSize];
                    for (int j = 0; j < hiddenSize; j++) {
                        dh[j] += dhFuture[j];
                        float da = dh[j] * (1f - h[j] * h[j]);
                        gBh[j] += da;
                        gWxh[j * model.vocabulary.length + inputs[t]] += da;

                        int recurrentBase = j * hiddenSize;
                        for (int k = 0; k < hiddenSize; k++) {
                            gWhh[recurrentBase + k] += da * hPrev[k];
                            dhPrevious[k] += model.whh[recurrentBase + k] * da;
                        }
                    }
                    dhFuture = dhPrevious;
                }

                double normSquared = sumSquares(gWxh) + sumSquares(gWhh)
                        + sumSquares(gWhy) + sumSquares(gBh) + sumSquares(gBy);
                float clip = 1f;
                double norm = Math.sqrt(normSquared);
                if (norm > 5.0) clip = (float) (5.0 / norm);

                model.optimizerStep++;
                double correction1 = 1.0 - Math.pow(beta1, model.optimizerStep);
                double correction2 = 1.0 - Math.pow(beta2, model.optimizerStep);
                float inverseSteps = 1f / steps;

                update(model.wxh, gWxh, model.mwxh, model.vwxh, inverseSteps, clip,
                        learningRate, beta1, beta2, epsilon, correction1, correction2);
                update(model.whh, gWhh, model.mwhh, model.vwhh, inverseSteps, clip,
                        learningRate, beta1, beta2, epsilon, correction1, correction2);
                update(model.why, gWhy, model.mwhy, model.vwhy, inverseSteps, clip,
                        learningRate, beta1, beta2, epsilon, correction1, correction2);
                update(model.bh, gBh, model.mbh, model.vbh, inverseSteps, clip,
                        learningRate, beta1, beta2, epsilon, correction1, correction2);
                update(model.by, gBy, model.mby, model.vby, inverseSteps, clip,
                        learningRate, beta1, beta2, epsilon, correction1, correction2);
            }

            model.lastTrainingLoss = (float) (epochLoss / Math.max(1L, epochTokens));
            if (listener != null) listener.onEpoch(epoch, epochs, model.lastTrainingLoss);
        }
        return model;
    }

    private static double sumSquares(float[] values) {
        double sum = 0.0;
        for (float value : values) sum += value * value;
        return sum;
    }

    private static void update(
            float[] parameters, float[] gradient, float[] firstMoment, float[] secondMoment,
            float inverseSteps, float clip, float learningRate, float beta1, float beta2,
            float epsilon, double correction1, double correction2
    ) {
        for (int i = 0; i < parameters.length; i++) {
            float g = gradient[i] * inverseSteps * clip;
            firstMoment[i] = beta1 * firstMoment[i] + (1f - beta1) * g;
            secondMoment[i] = beta2 * secondMoment[i] + (1f - beta2) * g * g;
            double mHat = firstMoment[i] / correction1;
            double vHat = secondMoment[i] / correction2;
            parameters[i] -= learningRate * (float) (mHat / (Math.sqrt(vHat) + epsilon));
        }
    }

    private float[] forward(int tokenId, float[] previous) {
        float[] current = new float[hiddenSize];
        int inputSize = vocabulary.length;
        for (int j = 0; j < hiddenSize; j++) {
            float sum = bh[j] + wxh[j * inputSize + tokenId];
            int base = j * hiddenSize;
            for (int k = 0; k < hiddenSize; k++) {
                sum += whh[base + k] * previous[k];
            }
            current[j] = (float) Math.tanh(sum);
        }
        return current;
    }

    private float[] probabilities(float[] hidden, float temperature) {
        float[] logits = new float[vocabulary.length];
        float max = Float.NEGATIVE_INFINITY;
        for (int k = 0; k < vocabulary.length; k++) {
            float sum = by[k];
            int base = k * hiddenSize;
            for (int j = 0; j < hiddenSize; j++) {
                sum += why[base + j] * hidden[j];
            }
            logits[k] = sum / temperature;
            if (logits[k] > max) max = logits[k];
        }

        double total = 0.0;
        for (int k = 0; k < logits.length; k++) {
            logits[k] = (float) Math.exp(logits[k] - max);
            total += logits[k];
        }
        if (!Double.isFinite(total) || total <= 0.0) {
            float uniform = 1f / logits.length;
            for (int k = 0; k < logits.length; k++) logits[k] = uniform;
        } else {
            for (int k = 0; k < logits.length; k++) logits[k] /= (float) total;
        }
        return logits;
    }

    public String generate(String prompt, int newCodepoints, float temperature, int topK) {
        if (newCodepoints < 1 || newCodepoints > 1000) {
            throw new IllegalArgumentException("Generation length must be between 1 and 1,000 characters.");
        }
        if (temperature < 0.15f || temperature > 2.0f) {
            throw new IllegalArgumentException("Temperature must be between 0.15 and 2.0.");
        }
        if (topK < 1 || topK > vocabulary.length) {
            throw new IllegalArgumentException("Top-k is outside the vocabulary size.");
        }

        String safePrompt = prompt == null ? "" : prompt;
        int[] promptPoints = safePrompt.codePoints().toArray();
        if (promptPoints.length > 1000) {
            throw new IllegalArgumentException("Prompt is too long (maximum 1,000 characters).");
        }

        float[] hidden = new float[hiddenSize];
        StringBuilder result = new StringBuilder(safePrompt);
        if (promptPoints.length == 0) {
            int seedToken = 0;
            hidden = forward(seedToken, hidden);
        } else {
            for (int cp : promptPoints) {
                Integer token = tokenIds.get(cp);
                if (token == null) {
                    throw new IllegalArgumentException(
                            "Your prompt contains a character not present in the training text. Add it to the text and retrain."
                    );
                }
                hidden = forward(token, hidden);
            }
        }

        for (int i = 0; i < newCodepoints; i++) {
            float[] probs = probabilities(hidden, temperature);
            int chosen = sampleTopK(probs, topK);
            result.appendCodePoint(vocabulary[chosen]);
            hidden = forward(chosen, hidden);
        }
        return result.toString();
    }

    private int sampleTopK(float[] probabilities, int topK) {
        int[] ids = new int[topK];
        float[] values = new float[topK];
        for (int id = 0; id < probabilities.length; id++) {
            float value = probabilities[id];
            for (int slot = 0; slot < topK; slot++) {
                if (value > values[slot]) {
                    for (int move = topK - 1; move > slot; move--) {
                        values[move] = values[move - 1];
                        ids[move] = ids[move - 1];
                    }
                    values[slot] = value;
                    ids[slot] = id;
                    break;
                }
            }
        }
        float sum = 0f;
        for (float value : values) sum += value;
        if (sum <= 0f) return ids[0];
        float draw = random.nextFloat() * sum;
        for (int i = 0; i < topK; i++) {
            draw -= values[i];
            if (draw <= 0f) return ids[i];
        }
        return ids[0];
    }

    public int getVocabularySize() { return vocabulary.length; }
    public int getHiddenSize() { return hiddenSize; }
    public float getLastTrainingLoss() { return lastTrainingLoss; }

    public void writeTo(DataOutputStream out) throws IOException {
        out.writeInt(MAGIC);
        out.writeInt(FORMAT_VERSION);
        out.writeInt(hiddenSize);
        out.writeInt(vocabulary.length);
        for (int cp : vocabulary) out.writeInt(cp);
        writeArray(out, wxh); writeArray(out, whh); writeArray(out, why);
        writeArray(out, bh); writeArray(out, by);
    }

    private void writeArray(DataOutputStream out, float[] values) throws IOException {
        out.writeInt(values.length);
        for (float value : values) out.writeFloat(value);
    }

    public static RnnLanguageModel readFrom(DataInputStream in, long seed) throws IOException {
        if (in.readInt() != MAGIC) throw new IOException("This file is not an OwnAI model.");
        int version = in.readInt();
        if (version != FORMAT_VERSION) throw new IOException("Unsupported OwnAI model version.");
        int hidden = in.readInt();
        int vocabSize = in.readInt();
        if (hidden < 8 || hidden > 128 || vocabSize < 2 || vocabSize > MAX_VOCAB) {
            throw new IOException("Model dimensions are invalid.");
        }
        int[] vocab = new int[vocabSize];
        for (int i = 0; i < vocabSize; i++) {
            int cp = in.readInt();
            if (!Character.isValidCodePoint(cp)) throw new IOException("Model vocabulary is invalid.");
            vocab[i] = cp;
        }
        RnnLanguageModel model = new RnnLanguageModel(vocab, hidden, seed);
        readArray(in, model.wxh); readArray(in, model.whh); readArray(in, model.why);
        readArray(in, model.bh); readArray(in, model.by);
        return model;
    }

    private static void readArray(DataInputStream in, float[] values) throws IOException {
        int length = in.readInt();
        if (length != values.length) throw new IOException("Model weight dimensions do not match.");
        for (int i = 0; i < length; i++) {
            float value = in.readFloat();
            if (!Float.isFinite(value)) throw new IOException("Model contains invalid weights.");
            values[i] = value;
        }
    }
}
