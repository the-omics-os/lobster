package initwizard

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"
)

// typedModel is the wizard at Smart Standardization, with the typed-questions
// and LaminDB questions asked as Python asks them ("" = not asked).
func typedModel(t *testing.T, typed, lamin string) WizardModel {
	t.Helper()
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv(typedQuestionsEnv, typed)
	t.Setenv(laminEnv, lamin)
	m := NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "result.json"))
	m.result.Provider = providerOmicsOS
	m.result.APIKey = "omx_synthetic_provider_key"
	m.step = stepOptionalKeys
	m.initOptionalKeys()
	m.optionalSub = subStepSmartStdConfirm
	return m
}

func TestTypedQuestionsNotAskedWithoutEnv(t *testing.T) {
	m := answer(t, typedModel(t, "", ""), "n") // decline Smart Standardization
	if !m.done || m.result.TypedQuestions != nil {
		t.Fatal("without LOBSTER_INIT_TYPED_QUESTIONS the wizard must finish with no answer")
	}
	raw, _ := json.Marshal(m.result)
	if strings.Contains(string(raw), "typed_questions") {
		t.Fatal("an unasked question must leave typed_questions out of the result")
	}
}

func TestTypedQuestionsFollowSmartStandardizationAndStartAtTheSavedAnswer(t *testing.T) {
	m := answer(t, typedModel(t, "1", ""), "n")
	if m.done || m.optionalSub != subStepTypedQuestionsConfirm {
		t.Fatal("the typed-questions question did not follow Smart Standardization")
	}
	if view := m.viewOptionalKeys(); !strings.Contains(view, "1,700") ||
		!strings.Contains(view, "(experimental)") {
		t.Fatal("the question with its cost and the experimental mark is missing")
	}
	m = press(t, m, "enter")
	if !m.done || m.result.TypedQuestions == nil || !*m.result.TypedQuestions {
		t.Fatal("Enter must keep the saved Yes")
	}
	raw, _ := json.Marshal(m.result)
	if !strings.Contains(string(raw), `"typed_questions":true`) {
		t.Fatalf("result JSON lacks the answer: %s", raw)
	}
}

func TestTypedQuestionsSavedNoIsKept(t *testing.T) {
	m := press(t, answer(t, typedModel(t, "0", ""), "n"), "enter")
	if !m.done || m.result.TypedQuestions == nil || *m.result.TypedQuestions {
		t.Fatal("Enter must keep the saved No")
	}
}

func TestTypedQuestionsComeBeforeLaminAndEscGoesBack(t *testing.T) {
	m := answer(t, typedModel(t, "1", "0"), "n")
	m = answer(t, m, "n") // typed questions: No
	if m.done || m.optionalSub != subStepLaminConfirm {
		t.Fatal("the LaminDB question must follow the typed-questions question")
	}
	m = press(t, m, "esc")
	if m.optionalSub != subStepTypedQuestionsConfirm || m.done {
		t.Fatal("esc on the LaminDB question must go back to typed questions")
	}
	m = press(t, m, "esc")
	if m.optionalSub != subStepSmartStdConfirm || m.done {
		t.Fatal("esc on typed questions must go back to Smart Standardization")
	}
	m = press(t, answer(t, answer(t, m, "n"), "y"), "enter")
	if !m.done || !*m.result.TypedQuestions || *m.result.LaminEnabled {
		t.Fatalf("want typed questions Yes and LaminDB No, got %+v", m.result)
	}
}

func TestLaminEscGoesBackToSmartStandardizationWhenTypedIsNotAsked(t *testing.T) {
	m := press(t, answer(t, typedModel(t, "", "0"), "n"), "esc")
	if m.optionalSub != subStepSmartStdConfirm || m.done {
		t.Fatal("esc on the LaminDB question must go back to Smart Standardization")
	}
}
