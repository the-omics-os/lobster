package initwizard

import (
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/the-omics-os/lobster-tui/internal/i18n"
)

// writeModels names a model catalog file the way go_tui_bridge does.
func writeModels(t *testing.T, body string) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "models.json")
	if err := os.WriteFile(path, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv(modelsEnv, path)
}

// modelStep opens the model step for provider.
func modelStep(t *testing.T, provider string) WizardModel {
	t.Helper()
	m := NewWizardModel("", "")
	m.result.Provider = provider
	m.advanceFromAPIKey()
	if m.step != stepModelSelect {
		t.Fatalf("step %v, want the model step", m.step)
	}
	return m
}

func offered(m WizardModel) []string {
	var values []string
	for _, item := range m.modelSelect.items {
		values = append(values, item.value)
	}
	return values
}

func TestModelStepOffersTheModelsPythonSends(t *testing.T) {
	writeModels(t, `{"ollama-cloud": [
		{"name": "kimi-k3", "description": "Hosted completion and tool-calling model", "is_default": false},
		{"name": "glm-5.3", "description": "Hosted completion and tool-calling model", "is_default": true}]}`)

	m := modelStep(t, providerOllamaCloud)

	want := []string{"kimi-k3", "glm-5.3", customModelSentinel}
	if got := offered(m); !reflect.DeepEqual(got, want) {
		t.Fatalf("offered %v, want %v", got, want)
	}
	if m.modelSelect.cursor != 1 {
		t.Fatalf("cursor at %d, want the default glm-5.3", m.modelSelect.cursor)
	}
}

// Descriptions from the Python side follow the wizard's language.
func TestModelStepTranslatesTheDescriptionsPythonSends(t *testing.T) {
	i18n.Set("zh")
	t.Cleanup(func() { i18n.Set("en") })
	writeModels(t, `{"ollama-cloud": [{"name": "gpt-oss:120b", "description": "Hosted GPT-OSS 120B"}]}`)

	m := modelStep(t, providerOllamaCloud)

	if label := m.modelSelect.items[0].label; !strings.Contains(label, i18n.P("Hosted GPT-OSS 120B")) ||
		strings.Contains(label, "Hosted GPT-OSS 120B") {
		t.Fatalf("label %q, want the Chinese description", label)
	}
}

func TestModelStepKeepsItsOwnListWithoutAUsableFile(t *testing.T) {
	var own []string
	for _, model := range providerModels()[providerOllamaCloud] {
		own = append(own, model.Name)
	}
	own = append(own, customModelSentinel)

	for name, body := range map[string]string{
		"not JSON":            "{",
		"other provider only": `{"anthropic": [{"name": "claude-sonnet-5-5"}]}`,
		"empty list":          `{"ollama-cloud": []}`,
		"no names":            `{"ollama-cloud": [{"name": ""}]}`,
	} {
		t.Run(name, func(t *testing.T) {
			writeModels(t, body)
			if got := offered(modelStep(t, providerOllamaCloud)); !reflect.DeepEqual(got, own) {
				t.Fatalf("offered %v, want the wizard's own %v", got, own)
			}
		})
	}
	t.Run("unset", func(t *testing.T) {
		t.Setenv(modelsEnv, "")
		if got := offered(modelStep(t, providerOllamaCloud)); !reflect.DeepEqual(got, own) {
			t.Fatalf("offered %v, want the wizard's own %v", got, own)
		}
	})
	t.Run("not written yet", func(t *testing.T) {
		t.Setenv(modelsEnv, filepath.Join(t.TempDir(), "models.json"))
		if got := offered(modelStep(t, providerOllamaCloud)); !reflect.DeepEqual(got, own) {
			t.Fatalf("offered %v, want the wizard's own %v", got, own)
		}
	})
}

// A long list shows a window that follows the cursor, so the screen keeps its
// title and help line in a small terminal.
func TestLongModelListScrollsWithTheCursor(t *testing.T) {
	var entries []string
	for i := 0; i < 30; i++ {
		entries = append(entries, fmt.Sprintf(`{"name": "model-%02d", "description": "d"}`, i))
	}
	writeModels(t, `{"ollama-cloud": [`+strings.Join(entries, ",")+`]}`)

	m := modelStep(t, providerOllamaCloud)
	screen := render(m)
	if !strings.Contains(screen, "model-00") || strings.Contains(screen, "model-29") {
		t.Fatalf("first screen should show the top of the list only:\n%s", screen)
	}
	if lines := strings.Count(screen, "\n"); lines > 24 {
		t.Fatalf("first screen has %d lines, want at most 24:\n%s", lines, screen)
	}

	for i := 0; i < 29; i++ {
		m = keys(m, "down")
	}
	screen = render(m)
	if !strings.Contains(screen, "model-29") || strings.Contains(screen, "model-00") {
		t.Fatalf("after moving down the screen should show the end of the list:\n%s", screen)
	}
}
