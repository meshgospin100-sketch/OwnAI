package com.ownai.mobile;

import org.junit.Test;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;

import static org.junit.Assert.*;

public class RnnLanguageModelTest {
    @Test
    public void trainsAndGeneratesWithoutExternalWeights() {
        String data = "abababababababababababababababababababababababab".repeat(3);
        RnnLanguageModel model = RnnLanguageModel.trainFromScratch(
                data, 5, 12, 1234L, null);
        assertEquals(2, model.getVocabularySize());
        assertTrue(Float.isFinite(model.getLastTrainingLoss()));
        String output = model.generate("ab", 30, 0.8f, 2);
        assertTrue(output.startsWith("ab"));
        assertEquals(32, output.length());
    }

    @Test
    public void modelWeightsCanBeSavedAndLoaded() throws Exception {
        RnnLanguageModel original = RnnLanguageModel.trainFromScratch(
                "hello ownai hello ownai hello ownai ".repeat(4), 3, 12, 99L, null);
        ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        try (DataOutputStream out = new DataOutputStream(bytes)) {
            original.writeTo(out);
        }

        RnnLanguageModel restored;
        try (DataInputStream in = new DataInputStream(
                new ByteArrayInputStream(bytes.toByteArray()))) {
            restored = RnnLanguageModel.readFrom(in, 42L);
        }

        assertEquals(original.getVocabularySize(), restored.getVocabularySize());
        assertEquals(original.getHiddenSize(), restored.getHiddenSize());
        assertTrue(restored.generate("hello", 10, 0.9f, 4).startsWith("hello"));
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsTooShortTrainingText() {
        RnnLanguageModel.trainFromScratch("tiny", 2, 12, 1L, null);
    }

    @Test(expected = IllegalArgumentException.class)
    public void rejectsPromptOutsideTrainingVocabulary() {
        RnnLanguageModel model = RnnLanguageModel.trainFromScratch(
                "aaaaaaaaabbbbbbbbbbaaaaaaaaaabbbbbbbbbb".repeat(3), 2, 12, 1L, null);
        model.generate("z", 5, 0.8f, 2);
    }
}
