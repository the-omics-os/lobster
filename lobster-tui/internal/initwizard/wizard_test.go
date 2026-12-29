package initwizard

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"

	"github.com/the-omics-os/lobster-tui/internal/i18n"
)

func TestResearchDescriptionMatchesCatalog(t *testing.T) {
	if initAgentPackages()[0].Name != "lobster-research" {
		t.Fatalf("unexpected first package %s", initAgentPackages()[0].Name)
	}
	if initAgentPackages()[0].Description != i18n.T("wizard.pkg.research") {
		t.Fatalf("description %q", initAgentPackages()[0].Description)
	}
}

func TestExpandSelectedPackagesExpandsPackageIDs(t *testing.T) {
	agents := expandSelectedPackages([]string{
		"lobster-research",
		"lobster-transcriptomics",
		"lobster-research",
	})

	expected := []string{
		"research_agent",
		"data_expert_agent",
		"transcriptomics_expert",
		"annotation_expert",
		"de_analysis_expert",
	}

	if len(agents) != len(expected) {
		t.Fatalf("expected %d agents, got %d: %#v", len(expected), len(agents), agents)
	}

	for i, agent := range expected {
		if agents[i] != agent {
			t.Fatalf("expected agents[%d] = %q, got %q", i, agent, agents[i])
		}
	}
}

func TestBuildOllamaSelectItemsDeduplicatesDetectedModels(t *testing.T) {
	items := buildOllamaSelectItems(ollamaStatus{
		Installed: true,
		Running:   true,
		Models:    []string{"gpt-oss:20b", "custom-local"},
	})

	counts := map[string]int{}
	for _, item := range items {
		counts[item.value]++
	}

	if counts["gpt-oss:20b"] != 1 {
		t.Fatalf("expected gpt-oss:20b exactly once, got %d", counts["gpt-oss:20b"])
	}
	if counts["custom-local"] != 1 {
		t.Fatalf("expected custom-local exactly once, got %d", counts["custom-local"])
	}
	if counts[customOllamaModel] != 1 {
		t.Fatalf("expected custom option exactly once, got %d", counts[customOllamaModel])
	}
}

func TestGetSmartStandardizationBeneficiaries(t *testing.T) {
	beneficiaries := getSmartStandardizationBeneficiaries([]string{
		"research_agent",
		"annotation_expert",
		"proteomics_expert",
	})

	expected := []string{"Annotation Expert", "Proteomics Expert"}
	if len(beneficiaries) != len(expected) {
		t.Fatalf("expected %d beneficiaries, got %d: %#v", len(expected), len(beneficiaries), beneficiaries)
	}

	for i, name := range expected {
		if beneficiaries[i] != name {
			t.Fatalf("expected beneficiaries[%d] = %q, got %q", i, name, beneficiaries[i])
		}
	}
}

// makeKeyPress creates a tea.KeyPressMsg for testing.
func makeKeyPress(key string) tea.KeyPressMsg {
	switch key {
	case "enter":
		return tea.KeyPressMsg{Code: tea.KeyEnter}
	case "esc":
		return tea.KeyPressMsg{Code: tea.KeyEscape}
	case "space":
		return tea.KeyPressMsg{Code: tea.KeySpace}
	case "up":
		return tea.KeyPressMsg{Code: tea.KeyUp}
	case "down":
		return tea.KeyPressMsg{Code: tea.KeyDown}
	case "tab":
		return tea.KeyPressMsg{Code: tea.KeyTab}
	default:
		// Single character.
		if len(key) == 1 {
			return tea.KeyPressMsg{Code: rune(key[0]), Text: key}
		}
		return tea.KeyPressMsg{}
	}
}

func TestMultiSelectToggleAndConfirm(t *testing.T) {
	ms := multiSelectModel{
		title: "Test",
		items: []multiSelectItem{
			{label: "A", value: "a", selected: false},
			{label: "B", value: "b", selected: false},
			{label: "C", value: "c", selected: true},
		},
	}

	// Enter with no additional selections (only C is selected) should work.
	ms, done, cancelled := ms.Update(makeKeyPress("enter"))
	if !done || cancelled {
		t.Fatal("expected done=true, cancelled=false for pre-selected item")
	}
	if selected := ms.Selected(); len(selected) != 1 || selected[0] != "c" {
		t.Fatalf("expected [c], got %v", selected)
	}

	// Reset and select items manually.
	ms.items[0].selected = false
	ms.items[1].selected = false
	ms.items[2].selected = false
	ms.cursor = 0

	// Toggle first item with space.
	ms, _, _ = ms.Update(makeKeyPress("space"))
	if !ms.items[0].selected {
		t.Fatal("expected item 0 to be selected after space")
	}

	// Move down and toggle second item.
	ms, _, _ = ms.Update(makeKeyPress("down"))
	ms, _, _ = ms.Update(makeKeyPress("space"))
	if !ms.items[1].selected {
		t.Fatal("expected item 1 to be selected after space")
	}

	// Confirm.
	ms, done, cancelled = ms.Update(makeKeyPress("enter"))
	if !done || cancelled {
		t.Fatal("expected done after enter with selections")
	}
	selected := ms.Selected()
	if len(selected) != 2 || selected[0] != "a" || selected[1] != "b" {
		t.Fatalf("expected [a, b], got %v", selected)
	}
}

func TestMultiSelectRejectsEmptySelection(t *testing.T) {
	ms := multiSelectModel{
		title: "Test",
		items: []multiSelectItem{
			{label: "A", value: "a", selected: false},
		},
	}
	ms, done, _ := ms.Update(makeKeyPress("enter"))
	if done {
		t.Fatal("should not advance with no selection")
	}
}

func TestMultiSelectCancel(t *testing.T) {
	ms := multiSelectModel{
		title: "Test",
		items: []multiSelectItem{
			{label: "A", value: "a", selected: true},
		},
	}
	_, _, cancelled := ms.Update(makeKeyPress("esc"))
	if !cancelled {
		t.Fatal("expected cancel on esc")
	}
}

func TestSingleSelectNavigateAndConfirm(t *testing.T) {
	ss := singleSelectModel{
		title: "Test",
		items: []singleSelectItem{
			{label: "A", value: "a"},
			{label: "B", value: "b"},
		},
		cursor: 0,
	}

	// Move down and select.
	ss, _, _, _ = ss.Update(makeKeyPress("down"))
	if ss.cursor != 1 {
		t.Fatalf("expected cursor=1, got %d", ss.cursor)
	}

	ss, val, done, _ := ss.Update(makeKeyPress("enter"))
	if !done || val != "b" {
		t.Fatalf("expected done=true, val=b, got done=%v, val=%s", done, val)
	}
}

func TestSingleSelectCancel(t *testing.T) {
	ss := singleSelectModel{
		title: "Test",
		items: []singleSelectItem{
			{label: "A", value: "a"},
		},
	}
	_, _, _, cancelled := ss.Update(makeKeyPress("esc"))
	if !cancelled {
		t.Fatal("expected cancel on esc")
	}
}

func TestConfirmModelYesNo(t *testing.T) {
	cm := confirmModel{title: "Test?", value: false}

	cm, _, _ = cm.Update(makeKeyPress("y"))
	cm, done, _ := cm.Update(makeKeyPress("enter"))
	if !done || !cm.value {
		t.Fatal("expected done=true, value=true after 'y', enter")
	}

	cm = confirmModel{title: "Test?", value: true}
	cm, _, _ = cm.Update(makeKeyPress("n"))
	cm, done, _ = cm.Update(makeKeyPress("enter"))
	if !done || cm.value {
		t.Fatal("expected done=true, value=false after 'n', enter")
	}
}

func TestConfirmModelCancel(t *testing.T) {
	cm := confirmModel{title: "Test?"}
	_, _, cancelled := cm.Update(makeKeyPress("esc"))
	if !cancelled {
		t.Fatal("expected cancel on esc")
	}
}

func TestWizardStartsAtProvider(t *testing.T) {
	m := NewWizardModel("", "")
	if m.step != stepProvider {
		t.Fatalf("expected stepProvider as initial step, got %d", m.step)
	}
}

func TestWizardModelCancellation(t *testing.T) {
	m := NewWizardModel("", "")

	// Esc on step 1 (provider) should cancel entirely.
	result, _ := m.Update(makeKeyPress("esc"))
	m = result.(WizardModel)
	if m.step != stepDone {
		t.Fatalf("expected stepDone after cancel, got %d", m.step)
	}
	r, err := m.Result()
	if !r.Cancelled {
		t.Fatal("expected Cancelled=true")
	}
	if err == nil {
		t.Fatal("expected non-nil error for cancellation")
	}
}

func TestWizardModelProviderSelectionInitializesAPIStep(t *testing.T) {
	m := NewWizardModel("", "")

	// Select Anthropic (index 1 — Omics-OS Cloud is at 0).
	result, _ := m.Update(makeKeyPress("down"))
	m = result.(WizardModel)
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.step != stepAPIKey {
		t.Fatalf("expected stepAPIKey, got %d", m.step)
	}
	if m.result.Provider != providerAnthropic {
		t.Fatalf("expected provider=anthropic, got %s", m.result.Provider)
	}
	if len(m.apiKeyInputs) != 1 {
		t.Fatalf("expected 1 API key input for anthropic, got %d", len(m.apiKeyInputs))
	}
}

func TestWizardModelBedrockHasTwoKeyInputs(t *testing.T) {
	m := NewWizardModel("", "")

	// Move to Bedrock (index 2 — Omics-OS Cloud is at 0, Anthropic at 1).
	result, _ := m.Update(makeKeyPress("down"))
	m = result.(WizardModel)
	result, _ = m.Update(makeKeyPress("down"))
	m = result.(WizardModel)
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.result.Provider != providerBedrock {
		t.Fatalf("expected bedrock, got %s", m.result.Provider)
	}
	if len(m.apiKeyInputs) != 2 {
		t.Fatalf("expected 2 API key inputs for bedrock, got %d", len(m.apiKeyInputs))
	}
}

func TestWizardModelOllamaUsesSelect(t *testing.T) {
	m := NewWizardModel("", "")

	// Move to Ollama (index 3 — Omics-OS Cloud at 0, Anthropic at 1, Bedrock at 2).
	for i := 0; i < 3; i++ {
		result, _ := m.Update(makeKeyPress("down"))
		m = result.(WizardModel)
	}
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.result.Provider != providerOllama {
		t.Fatalf("expected ollama, got %s", m.result.Provider)
	}
	// Ollama step uses ollamaSelect, not apiKeyInputs.
	if len(m.ollamaSelect.items) == 0 {
		t.Fatal("expected ollama select items to be populated")
	}
}

func TestWizardModelAnthropicGoesFromModelToAgents(t *testing.T) {
	m := NewWizardModel("", "")

	// Select Anthropic (index 1).
	result, _ := m.Update(makeKeyPress("down"))
	m = result.(WizardModel)
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Type something in API key and submit.
	for _, ch := range "sk-test" {
		result, _ = m.Update(tea.KeyPressMsg{Code: ch, Text: string(ch)})
		m = result.(WizardModel)
	}
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.step != stepModelSelect {
		t.Fatalf("expected stepModelSelect for anthropic, got %d", m.step)
	}

	// Accept default model selection.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.step != stepAgentPackages {
		t.Fatalf("expected stepAgentPackages after model select for anthropic, got %d", m.step)
	}
}

func TestWizardModelGeminiGoesFromModelToAgents(t *testing.T) {
	m := NewWizardModel("", "")

	// Select Gemini (index 5 — cloud providers precede it).
	for i := 0; i < 5; i++ {
		result, _ := m.Update(makeKeyPress("down"))
		m = result.(WizardModel)
	}
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.result.Provider != providerGemini {
		t.Fatalf("expected gemini, got %s", m.result.Provider)
	}

	// Type API key and submit.
	for _, ch := range "AIzaSyTest" {
		result, _ = m.Update(tea.KeyPressMsg{Code: ch, Text: string(ch)})
		m = result.(WizardModel)
	}
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Should go to model select (gemini has a model catalog).
	if m.step != stepModelSelect {
		t.Fatalf("expected stepModelSelect for gemini, got %d", m.step)
	}

	// Accept default model → agent packages.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.step != stepAgentPackages {
		t.Fatalf("expected stepAgentPackages after model select for gemini, got %d", m.step)
	}
}

func TestCloudEmptyKeyStaysAtCredentialStep(t *testing.T) {
	m := NewWizardModel("", "")

	// Select Omics-OS Cloud (index 0).
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)
	// "Yes, I have an account": the question comes before the key step.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.step != stepAPIKey {
		t.Fatalf("expected stepAPIKey, got %d", m.step)
	}
	if m.result.Provider != providerOmicsOS {
		t.Fatalf("expected omics-os, got %s", m.result.Provider)
	}

	// Empty input must not start OAuth or advance to a configured result.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.oauthWaiting || m.oauthCancel != nil || m.oauthAuthURL != "" {
		t.Fatal("empty Cloud key started unsupported OAuth")
	}
	if m.step != stepAPIKey {
		t.Fatal("empty Cloud key advanced beyond the credential step")
	}
	if m.oauthLastError == "" {
		t.Fatal("empty Cloud key needs actionable guidance")
	}
}

func TestOAuthSucceededSavesNothingAndAsksForAKey(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	m := NewWizardModel("", "")

	// Select omics-os -> stepAPIKey.
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)
	// "Yes, I have an account": the question comes before the key step.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Nothing starts the browser flow; should its message arrive, Lobster
	// saves no token and never writes the omics-os CLI's folder.
	m.oauthWaiting = true
	m.oauthCancel = make(chan struct{})
	result, _ = m.Update(oauthSucceededMsg{
		AccessToken: "test-token",
		Endpoint:    "https://app.omics-os.com",
	})
	m = result.(WizardModel)

	if m.oauthWaiting {
		t.Fatal("expected oauthWaiting=false after the message")
	}
	if m.result.OAuthAuthenticated {
		t.Fatal("expected no OAuth sign-in")
	}
	if m.step != stepAPIKey || m.oauthLastError == "" {
		t.Fatalf("expected the key step with guidance, got step %d", m.step)
	}
	if _, err := os.Stat(filepath.Join(home, ".config", "omics-os")); !os.IsNotExist(err) {
		t.Fatalf("the omics-os CLI's folder was touched: %v", err)
	}
}

func TestOAuthFailedRefocusesInput(t *testing.T) {
	m := NewWizardModel("", "")

	// Select omics-os -> stepAPIKey.
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)
	// "Yes, I have an account": the question comes before the key step.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Simulate OAuth waiting state.
	m.oauthWaiting = true
	m.oauthCancel = make(chan struct{})

	// Send oauthFailedMsg.
	result, _ = m.Update(oauthFailedMsg{Reason: "timeout"})
	m = result.(WizardModel)

	if m.oauthWaiting {
		t.Fatal("expected oauthWaiting=false after failure")
	}
	if m.step != stepAPIKey {
		t.Fatalf("expected stepAPIKey after OAuth failure, got %d", m.step)
	}
}

func TestEscDuringOAuthCancels(t *testing.T) {
	m := NewWizardModel("", "")

	// Select omics-os -> stepAPIKey.
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)
	// "Yes, I have an account": the question comes before the key step.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Simulate OAuth waiting state.
	m.oauthWaiting = true
	m.oauthCancel = make(chan struct{})

	// Press Esc.
	result, _ = m.Update(makeKeyPress("esc"))
	m = result.(WizardModel)

	if m.oauthWaiting {
		t.Fatal("expected oauthWaiting=false after esc")
	}
	if m.step != stepProvider {
		t.Fatalf("expected stepProvider after esc during OAuth, got %d", m.step)
	}
}

func TestCloudKeySkippedForOmicsOS(t *testing.T) {
	m := NewWizardModel("", "")

	// Navigate to optional keys with omics-os provider.
	m.result.Provider = providerOmicsOS
	m.initOptionalKeys()
	m.step = stepOptionalKeys

	// We're at NCBI confirm. Say no.
	m = keys(m, "n", "enter")

	// Should skip cloud and go to smart std.
	if m.optionalSub != subStepSmartStdConfirm {
		t.Fatalf("expected subStepSmartStdConfirm for omics-os, got %d", m.optionalSub)
	}
}

func TestNonOmicsEmptyKeyDoesNotTriggerOAuth(t *testing.T) {
	m := NewWizardModel("", "")

	// Select Anthropic (index 1).
	result, _ := m.Update(makeKeyPress("down"))
	m = result.(WizardModel)
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.result.Provider != providerAnthropic {
		t.Fatalf("expected anthropic, got %s", m.result.Provider)
	}

	// Press Enter with empty key — should NOT trigger OAuth.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	if m.oauthWaiting {
		t.Fatal("non-omics-os provider should NOT trigger OAuth on empty key")
	}
}

func TestCloudKeySkippedForOmicsOSAfterNCBIYes(t *testing.T) {
	m := NewWizardModel("", "")

	// Navigate to optional keys with omics-os provider.
	m.result.Provider = providerOmicsOS
	m.initOptionalKeys()
	m.step = stepOptionalKeys

	// NCBI confirm: say yes.
	m = keys(m, "y", "enter")
	var result tea.Model

	if m.optionalSub != subStepNCBIKey {
		t.Fatalf("expected subStepNCBIKey after 'y', got %d", m.optionalSub)
	}

	// Type a key and submit.
	for _, ch := range "test-ncbi-key" {
		result, _ = m.Update(tea.KeyPressMsg{Code: ch, Text: string(ch)})
		m = result.(WizardModel)
	}
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Should skip cloud and go to smart std for omics-os.
	if m.optionalSub != subStepSmartStdConfirm {
		t.Fatalf("expected subStepSmartStdConfirm after NCBI key for omics-os, got %d", m.optionalSub)
	}
}

func TestOAuthFieldsResetOnProviderChange(t *testing.T) {
	m := NewWizardModel("", "")

	// Select omics-os (index 0) to get to API key step.
	result, _ := m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)
	// "Yes, I have an account": the question comes before the key step.
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// Simulate having authenticated via OAuth.
	m.result.OAuthAuthenticated = true
	m.oauthLastError = "timeout"

	// Go back to provider step.
	result, _ = m.Update(makeKeyPress("esc"))
	m = result.(WizardModel)

	if m.step != stepProvider {
		t.Fatalf("expected stepProvider, got %d", m.step)
	}

	// Select a different provider (Anthropic, index 1).
	result, _ = m.Update(makeKeyPress("down"))
	m = result.(WizardModel)
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)

	// OAuth fields should be reset on provider change.
	if m.result.OAuthAuthenticated {
		t.Fatal("expected OAuthAuthenticated reset to false on provider change")
	}
	if m.oauthLastError != "" {
		t.Fatal("expected oauthLastError reset to empty on provider change")
	}
}

func TestOAuthSurvivesBackNavFromOptionalKeys(t *testing.T) {
	m := NewWizardModel("", "")

	// Set up as omics-os with OAuth completed.
	m.result.Provider = providerOmicsOS
	m.result.OAuthAuthenticated = true
	m.initOptionalKeys()
	m.step = stepOptionalKeys

	// Back out from NCBI confirm to agent packages step.
	result, _ := m.Update(makeKeyPress("esc"))
	m = result.(WizardModel)

	if m.step != stepAgentPackages {
		t.Fatalf("expected stepAgentPackages after back-nav from optional keys, got %d", m.step)
	}

	// OAuthAuthenticated should survive back-navigation (not reset).
	if !m.result.OAuthAuthenticated {
		t.Fatal("OAuthAuthenticated should survive back-navigation from optional keys")
	}
}

// No provider is asked for a separate Omics-OS Cloud key: NCBI leads straight
// to Smart Standardization, and back again.
func TestNoCloudKeyQuestionForOtherProviders(t *testing.T) {
	m := NewWizardModel("", "")
	m.result.Provider = providerAnthropic
	m.initOptionalKeys()
	m.step = stepOptionalKeys

	m = keys(m, "n", "enter")
	var result tea.Model
	if m.optionalSub != subStepSmartStdConfirm {
		t.Fatalf("expected subStepSmartStdConfirm after NCBI no, got %d", m.optionalSub)
	}
	if strings.Contains(render(m), "Omics-OS Cloud API Key") {
		t.Fatal("the wizard still shows the Omics-OS Cloud key question")
	}

	result, _ = m.Update(makeKeyPress("esc"))
	m = result.(WizardModel)
	if m.optionalSub != subStepNCBIConfirm {
		t.Fatalf("expected subStepNCBIConfirm after esc, got %d", m.optionalSub)
	}

	m = keys(m, "y", "enter")
	for _, ch := range "test-ncbi-key" {
		result, _ = m.Update(tea.KeyPressMsg{Code: ch, Text: string(ch)})
		m = result.(WizardModel)
	}
	result, _ = m.Update(makeKeyPress("enter"))
	m = result.(WizardModel)
	if m.optionalSub != subStepSmartStdConfirm {
		t.Fatalf("expected subStepSmartStdConfirm after the NCBI key, got %d", m.optionalSub)
	}
}

func TestResolveDefaultOllamaSelectChoice(t *testing.T) {
	items := []singleSelectItem{
		{label: "A", value: "a"},
		{label: "B", value: defaultOllamaModel},
		{label: "C", value: "c"},
	}
	idx := resolveDefaultOllamaSelectChoice(items)
	if idx != 1 {
		t.Fatalf("expected index 1 for default model, got %d", idx)
	}

	items2 := []singleSelectItem{
		{label: "X", value: "x"},
	}
	idx2 := resolveDefaultOllamaSelectChoice(items2)
	if idx2 != 0 {
		t.Fatalf("expected index 0 when default not found, got %d", idx2)
	}
}

func TestTrustedRouterWizardSelectionAndCredentials(t *testing.T) {
	m := NewWizardModel("", "")
	found := false
	for _, item := range m.providerSelect.items {
		if item.value == providerTrustedRouter {
			found = true
		}
	}
	if !found {
		t.Fatal("TrustedRouter missing from provider selector")
	}
	m.result.Provider = providerTrustedRouter
	m.initAPIKeyStep()
	if len(m.apiKeyInputs) != 1 || m.apiKeyInputs[0].EchoMode != textinput.EchoPassword {
		t.Fatal("TrustedRouter requires one masked key field")
	}
	m.apiKeyInputs[0].SetValue("test-only-key")
	m.collectAPIKeys()
	m.advanceFromAPIKey()
	if m.step != stepModelSelect {
		t.Fatal("TrustedRouter should offer model selection")
	}
	if got := m.modelSelect.items[m.modelSelect.cursor].value; got != "anthropic/claude-sonnet-5.5" {
		t.Fatalf("wrong TrustedRouter default %q", got)
	}
	if m.result.APIKey != "test-only-key" {
		t.Fatal("key not collected")
	}
}

func TestOllamaCloudWizardSelectionAndCredentials(t *testing.T) {
	m := NewWizardModel("", "")
	found := false
	for _, item := range m.providerSelect.items {
		if item.value == providerOllamaCloud {
			found = true
		}
	}
	if !found {
		t.Fatal("Ollama Cloud missing from provider selector")
	}
	m.result.Provider = providerOllamaCloud
	m.initAPIKeyStep()
	if len(m.apiKeyInputs) != 1 {
		t.Fatal("cloud requires one masked key field")
	}
	m.apiKeyInputs[0].SetValue("test-only-cloud-key")
	m.collectAPIKeys()
	m.advanceFromAPIKey()
	if m.step != stepModelSelect {
		t.Fatal("cloud should offer model selection")
	}
	if m.modelSelect.items[m.modelSelect.cursor].value != "glm-5.3" {
		t.Fatal("wrong cloud default")
	}
	if m.result.APIKey != "test-only-cloud-key" {
		t.Fatal("key not retained for adapter")
	}
}
