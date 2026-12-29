package initwizard

// Findings of the wizard walked in a real terminal (80x24 and 120x45).

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"
	"github.com/charmbracelet/x/ansi"

	"github.com/the-omics-os/lobster-tui/internal/i18n"
)

var ctrlC = tea.KeyPressMsg{Code: 'c', Mod: tea.ModCtrl}

func sized(m WizardModel, width int) WizardModel {
	model, _ := m.Update(tea.WindowSizeMsg{Width: width, Height: 24})
	return model.(WizardModel)
}

func typeText(m WizardModel, text string) WizardModel {
	for _, ch := range text {
		model, _ := m.Update(tea.KeyPressMsg{Code: ch, Text: string(ch)})
		m = model.(WizardModel)
	}
	return m
}

func atProvider(t *testing.T, provider string) WizardModel {
	t.Helper()
	m := NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "result.json"))
	model, _ := m.chooseProvider(provider)
	return model.(WizardModel)
}

func TestCtrlCCancelsAtEveryStep(t *testing.T) {
	t.Setenv("OPENAI_API_KEY", "")
	t.Setenv(typedQuestionsEnv, "1")
	t.Setenv(laminEnv, "0")
	fresh := func() WizardModel {
		return NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "result.json"))
	}
	optional := func(sub optionalKeySubStep) func() WizardModel {
		return func() WizardModel {
			m := fresh()
			m.result.Provider = providerAnthropic
			m.step = stepOptionalKeys
			m.initOptionalKeys()
			m.optionalSub = sub
			return m
		}
	}
	steps := map[string]func() WizardModel{
		"language": func() WizardModel {
			t.Setenv(askLangEnv, "1")
			defer os.Unsetenv(askLangEnv)
			return fresh()
		},
		"provider":       fresh,
		"account":        func() WizardModel { return keys(fresh(), "enter") },
		"access request": func() WizardModel { return keys(fresh(), "enter", "down", "enter") },
		"api key":        func() WizardModel { return typeText(atProvider(t, providerAnthropic), "sk-ant") },
		"second key":     func() WizardModel { return keys(typeText(atProvider(t, providerBedrock), "AKIA"), "tab") },
		"model":          func() WizardModel { return keys(typeText(atProvider(t, providerAnthropic), "sk-ant"), "enter") },
		"custom model": func() WizardModel {
			m := keys(typeText(atProvider(t, providerAnthropic), "sk-ant"), "enter")
			m.modelIsCustom = true
			return m
		},
		"ollama model": func() WizardModel {
			m := fresh()
			m.result.Provider = providerOllama
			m.step = stepAPIKey
			m.ollamaSelect = singleSelectModel{items: buildOllamaSelectItems(ollamaStatus{})}
			return m
		},
		"agent packages":  func() WizardModel { m := fresh(); m.step = stepAgentPackages; return m },
		"ncbi question":   optional(subStepNCBIConfirm),
		"ncbi key":        optional(subStepNCBIKey),
		"smart std":       optional(subStepSmartStdConfirm),
		"smart std key":   optional(subStepSmartStdKey),
		"typed questions": optional(subStepTypedQuestionsConfirm),
		"lamin":           optional(subStepLaminConfirm),
	}
	for name, build := range steps {
		m := build()
		model, cmd := m.Update(ctrlC)
		got := model.(WizardModel)
		if !got.done || !got.result.Cancelled || got.err == nil {
			t.Errorf("%s: Ctrl-C did not cancel the wizard", name)
			continue
		}
		if cmd == nil {
			t.Errorf("%s: Ctrl-C did not quit", name)
		} else if _, quit := cmd().(tea.QuitMsg); !quit {
			t.Errorf("%s: Ctrl-C did not quit", name)
		}
	}
}

func TestCtrlCWhileTheBrowserLoginWaitsStopsTheWait(t *testing.T) {
	m := atProvider(t, providerOmicsOS)
	m.oauthWaiting = true
	m.oauthCancel = make(chan struct{})
	wait := m.oauthCancel
	model, _ := m.Update(ctrlC)
	if got := model.(WizardModel); !got.result.Cancelled || got.oauthWaiting {
		t.Fatal("Ctrl-C at the browser login must cancel the wizard")
	}
	select {
	case <-wait:
	default:
		t.Fatal("the login wait was left running")
	}
}

func TestAnEmptyKeyIsRefusedForEveryKeyProvider(t *testing.T) {
	providers := []string{
		providerAnthropic, providerBedrock, providerGemini, providerAzure, providerOpenAI,
		providerOpenRouter, providerOllamaCloud, providerNebius, providerTrustedRouter, providerOmicsOS,
	}
	for _, provider := range providers {
		m := atProvider(t, provider)
		fields := len(m.apiKeyInputs)
		for i := 0; i < fields; i++ {
			m = keys(m, "enter")
		}
		if m.step != stepAPIKey {
			t.Errorf("%s: an empty key went on to step %d", provider, m.step)
			continue
		}
		want := "Fill in this field to continue, or press esc to choose another provider."
		if provider == providerOmicsOS {
			want = "Omics-OS Cloud API key is required"
		}
		if !strings.Contains(flat(render(m)), want) {
			t.Errorf("%s: no word that the key is required: %q", provider, flat(render(m)))
		}
		m = typeText(m, "   ")
		m = keys(m, "enter")
		if m.step != stepAPIKey {
			t.Errorf("%s: a key of spaces was taken", provider)
		}
	}
}

func TestEveryFieldOfATwoFieldKeyIsRequired(t *testing.T) {
	for _, provider := range []string{providerBedrock, providerAzure} {
		m := keys(typeText(atProvider(t, provider), "first"), "enter", "enter")
		if m.step != stepAPIKey || m.apiKeyFocusIdx != 1 {
			t.Errorf("%s: an empty second field was taken (step %d, field %d)", provider, m.step, m.apiKeyFocusIdx)
		}
		m = atProvider(t, provider)
		m = keys(m, "tab")
		m = keys(typeText(m, "second"), "enter")
		if m.step != stepAPIKey || m.apiKeyFocusIdx != 0 {
			t.Errorf("%s: an empty first field was taken (step %d, field %d)", provider, m.step, m.apiKeyFocusIdx)
		}
		m = keys(typeText(m, "first"), "enter", "enter")
		if m.step == stepAPIKey {
			t.Errorf("%s: both fields filled and still asked", provider)
		}
	}
}

func TestAKeyGoesOn(t *testing.T) {
	m := keys(typeText(atProvider(t, providerAnthropic), "sk-ant-synthetic"), "enter")
	if m.step != stepModelSelect || m.result.APIKey != "sk-ant-synthetic" {
		t.Fatalf("a key did not go on: step %d", m.step)
	}
}

func TestYesAndNoMoveTheChoiceAndEnterAnswers(t *testing.T) {
	cm := confirmModel{title: "Q", value: true}
	cm, done, _ := cm.Update(makeKeyPress("n"))
	if done || cm.value {
		t.Fatal("n must choose No and wait for enter, as the hint says")
	}
	cm, done, _ = cm.Update(makeKeyPress("y"))
	if done || !cm.value {
		t.Fatal("y must choose Yes and wait for enter")
	}
	cm, done, _ = cm.Update(makeKeyPress("enter"))
	if !done || !cm.value {
		t.Fatal("enter must answer with the choice")
	}
}

func TestNThenEnterAnswersOneQuestion(t *testing.T) {
	m := typedModel(t, "1", "0")
	m = keys(m, "n", "enter") // Smart Standardization: No
	if m.optionalSub != subStepTypedQuestionsConfirm || m.result.TypedQuestions != nil {
		t.Fatal("n, enter must answer only the question on screen")
	}
}

// assertWraps checks that no line is wider than width and that every phrase
// is on screen whole.
func assertWraps(t *testing.T, name, view string, width int, phrases ...string) {
	t.Helper()
	for _, line := range strings.Split(view, "\n") {
		if w := lipgloss.Width(line); w > width {
			t.Errorf("%s: a %d-column line in %d columns: %q", name, w, width, ansi.Strip(line))
		}
	}
	screen := flat(ansi.Strip(view))
	for _, phrase := range phrases {
		if !strings.Contains(screen, phrase) {
			t.Errorf("%s at %d columns: %q is cut: %q", name, width, phrase, screen)
		}
	}
}

func TestListsAndTextsWrapAtTheWindowWidth(t *testing.T) {
	catalog := filepath.Join(t.TempDir(), "models.json")
	if err := os.WriteFile(catalog, []byte(`{"openai": [
		{"name": "gpt-5.5", "description": "Default - best balance of capability, speed and cost", "is_default": true},
		{"name": "gpt-4o-2024-05-13-long-model-name", "description": "Deprecated by the vendor; move to a newer model"}
	]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv(modelsEnv, catalog)
	for _, width := range []int{80, 120} {
		m := sized(NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "r.json")), width)
		m.step = stepAgentPackages
		assertWraps(t, "agent packages", m.View().Content, width,
			"[experimental]", "Protein structure visualization (PyMOL, PDB) (1 agent)",
			"Drug discovery, cheminformatics, and translational")

		m = keys(typeText(sized(atProvider(t, providerOpenAI), width), "sk-synthetic"), "enter")
		assertWraps(t, "models", m.View().Content, width,
			"Deprecated by the vendor; move to a newer model",
			"Default - best balance of capability, speed and cost")

		m = sized(atProvider(t, providerOmicsOS), width)
		assertWraps(t, "omics-os key", m.View().Content, width,
			"omics-os login --device", "The key is saved, not checked.")

		m = sized(NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "r.json")), width)
		m.result.Provider = providerOllama
		m.step = stepAPIKey
		status := ollamaStatus{}
		m.ollamaSelect = singleSelectModel{
			title:       "Ollama Model",
			description: buildOllamaModelDescription(status),
			items:       buildOllamaSelectItems(status),
		}
		assertWraps(t, "ollama", m.View().Content, width,
			"install.sh | sh`, then pick a model now or later.")
	}
}

func TestListsWrapInChinese(t *testing.T) {
	i18n.Set("zh")
	defer i18n.Set("en")
	m := sized(NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "r.json")), 80)
	m.agentSelect = buildAgentSelect(m.theme)
	m.step = stepAgentPackages
	assertWraps(t, "agent packages (zh)", m.View().Content, 80, strings.TrimSpace(i18n.P(" [experimental]")))
}

// With no width set, an input showed only the first character of its
// placeholder ("> P" for "Paste your API key from app.omics-os.com/account").
func TestPlaceholdersShowWhole(t *testing.T) {
	providers := []string{
		providerAnthropic, providerBedrock, providerGemini, providerAzure, providerOpenAI,
		providerOpenRouter, providerOllamaCloud, providerNebius, providerTrustedRouter, providerOmicsOS,
	}
	for _, provider := range providers {
		m := sized(atProvider(t, provider), 80)
		for i, input := range m.apiKeyInputs {
			if i > 0 {
				m = keys(m, "tab")
			}
			if !strings.Contains(flat(render(m)), input.Placeholder) {
				t.Errorf("%s: placeholder %q is cut: %q", provider, input.Placeholder, flat(render(m)))
			}
		}
	}
	m := keys(typeText(sized(atProvider(t, providerAnthropic), 80), "sk-ant"), "enter")
	m.modelIsCustom = true
	if want := m.modelCustom.Placeholder; !strings.Contains(flat(render(m)), want) {
		t.Errorf("custom model placeholder %q is cut", want)
	}
	m = sized(typedModel(t, "", ""), 80)
	m.optionalSub = subStepNCBIKey
	if !strings.Contains(flat(render(m)), "your-ncbi-api-key") {
		t.Errorf("NCBI placeholder is cut: %q", flat(render(m)))
	}
}

// The package list said "esc: cancel", but esc there goes back a step.
func TestThePackagesHintSaysWhatEscDoes(t *testing.T) {
	m := keys(typeText(atProvider(t, providerAnthropic), "sk-ant"), "enter", "enter")
	if m.step != stepAgentPackages {
		t.Fatalf("not at the package list: step %d", m.step)
	}
	if view := ansi.Strip(m.View().Content); !strings.Contains(view, "esc: back") {
		t.Errorf("the package list does not say esc goes back:\n%s", view)
	}
	back := keys(m, "esc")
	if back.done || back.step != stepModelSelect {
		t.Errorf("esc on the package list: done %v, step %d", back.done, back.step)
	}
}

// Ctrl-C and esc both cancel, but only Ctrl-C is an interrupt: lobster init
// exits 130 for it and 1 for esc, as the CLI exit-code table says.
func TestCtrlCIsAnInterruptAndEscIsNot(t *testing.T) {
	m := NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "result.json"))
	model, _ := m.Update(ctrlC)
	if got := model.(WizardModel).result; !got.Cancelled || !got.Interrupted {
		t.Errorf("Ctrl-C: cancelled %v, interrupted %v", got.Cancelled, got.Interrupted)
	}
	if out, _ := json.Marshal(model.(WizardModel).result); !strings.Contains(string(out), `"interrupted":true`) {
		t.Errorf("Ctrl-C result JSON has no interrupted flag: %s", out)
	}

	esc := keys(NewWizardModel("lobster-dark", filepath.Join(t.TempDir(), "result.json")), "esc")
	if !esc.result.Cancelled || esc.result.Interrupted {
		t.Errorf("esc: cancelled %v, interrupted %v", esc.result.Cancelled, esc.result.Interrupted)
	}
}
