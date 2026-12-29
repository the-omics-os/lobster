// Package initwizard provides the interactive init wizard for lobster-tui.
//
// The wizard collects configuration in up to six steps:
//  0. Language (Select) — only when LOBSTER_INIT_ASK_LANG=1; the rest of the
//     wizard switches to the chosen language immediately
//  1. Provider selection (Select)
//  2. API key entry (Input, provider-specific)
//  3. Model selection — cloud providers only (Select + custom input)
//  4. Agent package selection (MultiSelect)
//  5. Optional keys — NCBI, Smart Standardization and, when asked, typed
//     questions and the LaminDB catalog (Confirm + Input)
//
// There is no profile step: a profile chooses no model, so asking for one
// after the model step only offered other models by name.
//
// On completion, a single JSON object is written to stdout and the process
// exits 0. On user cancellation, {"cancelled":true} is written and the
// process exits 1.
package initwizard

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"

	"github.com/the-omics-os/lobster-tui/internal/i18n"
	"strings"

	"charm.land/bubbles/v2/textinput"
	tea "charm.land/bubbletea/v2"
	"charm.land/lipgloss/v2"

	lobsterTheme "github.com/the-omics-os/lobster-tui/internal/theme"
)

// ---------------------------------------------------------------------------
// Output schema
// ---------------------------------------------------------------------------

// WizardResult is the JSON object written to stdout on wizard completion.
type WizardResult struct {
	Provider                      string   `json:"provider"`
	APIKey                        string   `json:"api_key"`
	APIKeySecondary               string   `json:"api_key_secondary"`
	Agents                        []string `json:"agents"`
	NCBIKey                       string   `json:"ncbi_key"`
	OllamaModel                   string   `json:"ollama_model"`
	ModelID                       string   `json:"model_id"`
	SmartStandardizationEnabled   bool     `json:"smart_standardization_enabled"`
	SmartStandardizationOpenAIKey string   `json:"smart_standardization_openai_key"`
	OAuthAuthenticated            bool     `json:"oauth_authenticated"`
	LaminEnabled                  *bool    `json:"lamin_enabled,omitempty"`   // nil: not asked
	TypedQuestions                *bool    `json:"typed_questions,omitempty"` // nil: not asked
	Cancelled                     bool     `json:"cancelled"`
	Interrupted                   bool     `json:"interrupted,omitempty"` // cancelled by Ctrl-C
	Lang                          string   `json:"lang,omitempty"`
}

// ---------------------------------------------------------------------------
// Provider constants
// ---------------------------------------------------------------------------

const (
	providerAnthropic     = "anthropic"
	providerBedrock       = "bedrock"
	providerOllama        = "ollama"
	providerGemini        = "gemini"
	providerAzure         = "azure"
	providerOpenAI        = "openai"
	providerOmicsOS       = "omics-os"
	providerOpenRouter    = "openrouter"
	providerNebius        = "nebius"
	providerOllamaCloud   = "ollama-cloud"
	providerTrustedRouter = "trustedrouter"
	customOllamaModel     = "__custom_ollama_model__"
	defaultOllamaModel    = "gpt-oss:20b"
)

type initAgentPackage struct {
	Name         string
	Description  string
	Agents       []string
	Default      bool
	Experimental bool
}

type ollamaStatus struct {
	Installed bool
	Version   string
	Running   bool
	Models    []string
}

// initAgentPackages is a function so descriptions follow the current language.
func initAgentPackages() []initAgentPackage {
	return []initAgentPackage{
		{
			Name:        "lobster-research",
			Description: i18n.T("wizard.pkg.research"),
			Agents:      []string{"research_agent", "data_expert_agent"},
			Default:     true,
		},
		{
			Name:        "lobster-transcriptomics",
			Description: i18n.T("wizard.pkg.transcriptomics"),
			Agents:      []string{"transcriptomics_expert", "annotation_expert", "de_analysis_expert"},
			Default:     true,
		},
		{
			Name:        "lobster-visualization",
			Description: i18n.T("wizard.pkg.visualization"),
			Agents:      []string{"visualization_expert_agent"},
		},
		{
			Name:        "lobster-genomics",
			Description: i18n.T("wizard.pkg.genomics"),
			Agents:      []string{"genomics_expert", "variant_analysis_expert"},
		},
		{
			Name:        "lobster-proteomics",
			Description: i18n.T("wizard.pkg.proteomics"),
			Agents:      []string{"proteomics_expert", "proteomics_de_analysis_expert", "biomarker_discovery_expert"},
		},
		{
			Name:        "lobster-metabolomics",
			Description: i18n.T("wizard.pkg.metabolomics"),
			Agents:      []string{"metabolomics_expert"},
		},
		{
			Name:         "lobster-ml",
			Description:  i18n.T("wizard.pkg.ml"),
			Agents:       []string{"machine_learning_expert", "feature_selection_expert", "survival_analysis_expert"},
			Experimental: true,
		},
		{
			Name:         "lobster-drug-discovery",
			Description:  i18n.T("wizard.pkg.drug"),
			Agents:       []string{"drug_discovery_expert", "cheminformatics_expert", "clinical_dev_expert", "pharmacogenomics_expert"},
			Experimental: true,
		},
		{
			Name:         "lobster-metadata",
			Description:  i18n.T("wizard.pkg.metadata"),
			Agents:       []string{"metadata_assistant"},
			Experimental: true,
		},
		{
			Name:         "lobster-structural-viz",
			Description:  i18n.T("wizard.pkg.structure"),
			Agents:       []string{"protein_structure_visualization_expert"},
			Experimental: true,
		},
	}
}

// curatedOllamaModels is a function so descriptions follow the current language.
func curatedOllamaModels() []struct {
	Name        string
	Description string
} {
	return []struct {
		Name        string
		Description string
	}{
		{Name: "qwen3:8b", Description: i18n.T("wizard.model.fast")},
		{Name: "qwen3:14b", Description: i18n.T("wizard.model.stronger")},
		{Name: "gpt-oss:20b", Description: i18n.T("wizard.model.best")},
		{Name: "qwen3:30b-a3b", Description: i18n.T("wizard.model.highest")},
	}
}

// customModelSentinel is the value used for the "Other model" option.
const customModelSentinel = "__custom_model__"

// modelChoice is one model offered at the model selection step.
type modelChoice struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	IsDefault   bool   `json:"is_default"`
}

// modelsFor returns the models offered for provider: the Python side's list in
// the modelsEnv file when it has one, else providerModels.
func modelsFor(provider string) []modelChoice {
	if raw, err := os.ReadFile(os.Getenv(modelsEnv)); err == nil {
		var catalog map[string][]modelChoice
		if json.Unmarshal(raw, &catalog) == nil {
			var models []modelChoice
			for _, model := range catalog[provider] {
				if model.Name != "" {
					model.Description = i18n.P(model.Description)
					models = append(models, model)
				}
			}
			if len(models) > 0 {
				return models
			}
		}
	}
	return providerModels()[provider]
}

// providerModels gives each cloud provider's default model, for the model
// selection step when the Python side sent no list (modelsEnv). Python owns the
// catalogs: a Python test pins every default here to the Python one, and the
// "Other model" entry takes any other ID. providerModels is a function so
// descriptions follow the current language.
func providerModels() map[string][]modelChoice {
	return map[string][]modelChoice{
		providerAnthropic: {
			{Name: "claude-sonnet-5-5", Description: i18n.P("Claude Sonnet 5.5 — best balance of capability, speed & cost"), IsDefault: true},
		},
		providerBedrock: {
			{Name: "global.anthropic.claude-sonnet-5-5", Description: i18n.P("Claude Sonnet 5.5 — best balance of capability, speed & cost"), IsDefault: true},
		},
		providerOpenAI: {
			{Name: "gpt-6.2-sol", Description: i18n.P("Default - best balance of capability, speed and cost"), IsDefault: true},
		},
		providerGemini: {
			{Name: "gemini-4-neon", Description: i18n.P("Default - best balance of capability, speed and cost"), IsDefault: true},
		},
		providerAzure: {
			{Name: "gpt-6.2-sol", Description: i18n.P("Default - best balance of capability, speed and cost"), IsDefault: true},
		},
		providerOpenRouter: {
			{Name: "anthropic/claude-sonnet-5.5", Description: i18n.P("Default - best balance of capability, speed and cost"), IsDefault: true},
		},
		providerOllamaCloud: {
			{Name: "glm-5.3", Description: i18n.P("Hosted completion and tool-calling model"), IsDefault: true},
		},
		providerNebius: {
			{Name: "Qwen/Qwen3-30B-A3B-Instruct-2507", Description: i18n.P("Qwen3 30B A3B — versatile, 262k context"), IsDefault: true},
		},
		providerTrustedRouter: {
			{Name: "anthropic/claude-sonnet-5.5", Description: i18n.P("Default - best balance of capability, speed and cost"), IsDefault: true},
		},
	}
}

var smartStandardizationAgentLabels = map[string]string{
	"metadata_assistant":     "Metadata Assistant",
	"transcriptomics_expert": "Transcriptomics Expert",
	"annotation_expert":      "Annotation Expert",
	"proteomics_expert":      "Proteomics Expert",
}

// ---------------------------------------------------------------------------
// Wizard steps
// ---------------------------------------------------------------------------

type wizardStep int

const (
	stepProvider wizardStep = iota
	stepAPIKey
	stepModelSelect
	stepAgentPackages
	stepOptionalKeys
	stepDone
	stepLanguage
	stepOmicsAccount  // "Do you have an Omics-OS account?" after choosing Omics-OS Cloud
	stepAccessRequest // the No answer: the access-request page, waiting for Enter
)

// accessNoticeWidth is the column width the access-request message wraps to.
const accessNoticeWidth = 72

// accessRequestURL is where someone without an Omics-OS account asks for access.
const accessRequestURL = "https://www.omics-os.com/early-access"

const (
	answerHasAccount = "yes"
	answerNoAccount  = "no"
)

// askLangEnv makes the wizard start with the language screen.
const askLangEnv = "LOBSTER_INIT_ASK_LANG"

// laminEnv asks the LaminDB catalog question last; "1" or "0" is the answer it
// starts at. Unset: not asked, and the result carries no answer.
const laminEnv = "LOBSTER_INIT_LAMIN"

// typedQuestionsEnv asks the typed-questions question before the LaminDB one, in
// the same way: "1" or "0" is the answer it starts at; unset, not asked.
const typedQuestionsEnv = "LOBSTER_INIT_TYPED_QUESTIONS"

// packagesEnv names the agent packages ticked at the start, comma-separated
// (the workspace's saved experts). Unset or empty: each package's Default.
const packagesEnv = "LOBSTER_INIT_PACKAGES"

// modelsEnv names a JSON file with each provider's models, written by the
// Python side from the catalog `lobster config` uses (Ollama Cloud: the live
// list): {"provider": [{"name", "description", "is_default"}]}. Unset, not
// written yet, unreadable or without the provider: the list in providerModels.
const modelsEnv = "LOBSTER_INIT_MODELS_FILE"

const laminTitle = "LaminDB catalog"

// laminText is the same English text as lamin_commands.init_question (one zh entry).
const laminText = "Record what Lobster does in a LaminDB catalog? Datasets saved in the " +
	"workspace, sessions and exported notebooks are recorded with versions and " +
	"hashes; `lobster lamin ls` lists them. The catalog lives in the workspace, " +
	"works offline and contacts no server. Optional; needs lobster-ai[lamin]. " +
	"If you later point Lobster at a LaminDB instance of your own (`lobster " +
	"lamin use`), saved files are copied into that instance's storage (a local " +
	"folder, or S3 with s3fs installed), and LaminDB contacts Lamin's servers " +
	"(lamin.ai) only if the instance is registered there, as every instance " +
	"with S3 storage is."

// typedQuestionsPrompt is the same English text as typed_questions.init_prompt.
const typedQuestionsPrompt = "Use typed questions? (experimental)"

// typedQuestionsText is the same English text as typed_questions.init_question.
const typedQuestionsText = "When Lobster needs a decision from you, it can show an interactive " +
	"on-screen component in the terminal (a slider, options or a plate of " +
	"samples), so you can answer in one step instead of going back and forth. " +
	"This uses about 1,700 more tokens per request. If you turn it off, " +
	"Lobster asks in plain text. Change it any time: " +
	"`lobster config typed-questions on` or `off`."

// initLanguages are shown in their own language and never translated.
var initLanguages = []singleSelectItem{
	{label: "English", value: "en"},
	{label: "简体中文 (Simplified Chinese)", value: "zh"},
}

// optionalKeySubStep tracks sub-phases within stepOptionalKeys.
type optionalKeySubStep int

const (
	subStepNCBIConfirm optionalKeySubStep = iota
	subStepNCBIKey
	subStepSmartStdConfirm
	subStepSmartStdKey
	subStepTypedQuestionsConfirm
	subStepLaminConfirm
	subStepOptionalDone
)

// ---------------------------------------------------------------------------
// Sub-models: multiSelect
// ---------------------------------------------------------------------------

type multiSelectItem struct {
	label    string
	value    string
	selected bool
}

type multiSelectModel struct {
	title       string
	description string
	items       []multiSelectItem
	cursor      int
}

func (m multiSelectModel) Update(msg tea.Msg) (multiSelectModel, bool, bool) {
	km, ok := msg.(tea.KeyPressMsg)
	if !ok {
		return m, false, false
	}
	switch km.String() {
	case "up", "k":
		if m.cursor > 0 {
			m.cursor--
		}
	case "down", "j":
		if m.cursor < len(m.items)-1 {
			m.cursor++
		}
	case "space":
		m.items[m.cursor].selected = !m.items[m.cursor].selected
	case "enter":
		// Validate at least one selected.
		count := 0
		for _, item := range m.items {
			if item.selected {
				count++
			}
		}
		if count > 0 {
			return m, true, false // done
		}
	case "esc":
		return m, false, true // cancelled
	}
	return m, false, false
}

// View wraps the description and each item to width (0: not known yet).
func (m multiSelectModel) View(th *lobsterTheme.Theme, width int) string {
	titleStyle := lipgloss.NewStyle().Foreground(th.Colors.Primary).Bold(true)
	descStyle := lipgloss.NewStyle().Foreground(th.Colors.TextMuted)
	cursorStyle := lipgloss.NewStyle().Foreground(th.Colors.Accent2)
	selectedStyle := lipgloss.NewStyle().Foreground(th.Colors.Success)
	unselectedStyle := lipgloss.NewStyle().Foreground(th.Colors.Text)

	var sb strings.Builder
	sb.WriteString(titleStyle.Render(i18n.P(m.title)) + "\n")
	if m.description != "" {
		sb.WriteString(descStyle.Width(proseWidth(width)).Render(i18n.P(m.description)) + "\n")
	}
	sb.WriteString("\n")

	for i, item := range m.items {
		cursor := "  "
		if i == m.cursor {
			cursor = cursorStyle.Render("> ")
		}

		checkbox := "[ ] "
		style := unselectedStyle
		if item.selected {
			checkbox = selectedStyle.Render("[x] ")
			style = selectedStyle
		}

		sb.WriteString(cursor + checkbox + hang(style, item.label, 6, width) + "\n")
	}

	sb.WriteString("\n" + descStyle.Render(i18n.P("space: toggle  enter: confirm  esc: back")))
	return sb.String()
}

func (m multiSelectModel) Selected() []string {
	var result []string
	for _, item := range m.items {
		if item.selected {
			result = append(result, item.value)
		}
	}
	return result
}

// ---------------------------------------------------------------------------
// Sub-models: singleSelect
// ---------------------------------------------------------------------------

type singleSelectItem struct {
	label string
	value string
}

// maxVisibleItems is how many choices a list shows at once; a longer list
// scrolls with the cursor.
const maxVisibleItems = 12

type singleSelectModel struct {
	title       string
	description string
	items       []singleSelectItem
	cursor      int
	// rawLabels renders item labels as written, without translation.
	rawLabels bool
}

func (m singleSelectModel) Update(msg tea.Msg) (singleSelectModel, string, bool, bool) {
	km, ok := msg.(tea.KeyPressMsg)
	if !ok {
		return m, "", false, false
	}
	switch km.String() {
	case "up", "k":
		if m.cursor > 0 {
			m.cursor--
		}
	case "down", "j":
		if m.cursor < len(m.items)-1 {
			m.cursor++
		}
	case "enter":
		return m, m.items[m.cursor].value, true, false
	case "esc":
		return m, "", false, true
	}
	return m, "", false, false
}

// View wraps the description and each item to width (0: not known yet).
func (m singleSelectModel) View(th *lobsterTheme.Theme, width int) string {
	titleStyle := lipgloss.NewStyle().Foreground(th.Colors.Primary).Bold(true)
	descStyle := lipgloss.NewStyle().Foreground(th.Colors.TextMuted)
	cursorStyle := lipgloss.NewStyle().Foreground(th.Colors.Accent2)
	itemStyle := lipgloss.NewStyle().Foreground(th.Colors.Text)

	var sb strings.Builder
	sb.WriteString(titleStyle.Render(i18n.P(m.title)) + "\n")
	if m.description != "" {
		sb.WriteString(descStyle.Width(proseWidth(width)).Render(i18n.P(m.description)) + "\n")
	}
	sb.WriteString("\n")

	start, end := 0, len(m.items)
	if end > maxVisibleItems {
		start = min(max(m.cursor-maxVisibleItems/2, 0), end-maxVisibleItems)
		end = start + maxVisibleItems
	}
	if start > 0 {
		sb.WriteString(descStyle.Render("  ↑") + "\n")
	}
	for i := start; i < end; i++ {
		item := m.items[i]
		cursor := "  "
		if i == m.cursor {
			cursor = cursorStyle.Render("> ")
		}
		label := item.label
		if !m.rawLabels {
			label = i18n.P(label)
		}
		sb.WriteString(cursor + hang(itemStyle, label, 2, width) + "\n")
	}
	if end < len(m.items) {
		sb.WriteString(descStyle.Render("  ↓") + "\n")
	}

	sb.WriteString("\n" + descStyle.Render(i18n.P("enter: select  esc: back")))
	return sb.String()
}

// ---------------------------------------------------------------------------
// Sub-models: confirmModel
// ---------------------------------------------------------------------------

type confirmModel struct {
	title       string
	description string
	value       bool
}

func (m confirmModel) Update(msg tea.Msg) (confirmModel, bool, bool) {
	km, ok := msg.(tea.KeyPressMsg)
	if !ok {
		return m, false, false
	}
	// y and n choose, as the hint says; enter answers. Answering on y or n made
	// "n, enter" answer the next question too.
	switch km.String() {
	case "y", "Y", "left", "h":
		m.value = true
	case "n", "N", "right", "l":
		m.value = false
	case "enter":
		return m, true, false
	case "esc":
		return m, false, true
	}
	return m, false, false
}

// View wraps the title and the description to width: the renderer cuts a
// line wider than the window.
func (m confirmModel) View(th *lobsterTheme.Theme, width int) string {
	titleStyle := lipgloss.NewStyle().Foreground(th.Colors.Primary).Bold(true)
	descStyle := lipgloss.NewStyle().Foreground(th.Colors.TextMuted)
	activeStyle := lipgloss.NewStyle().Foreground(th.Colors.Success).Bold(true)
	inactiveStyle := lipgloss.NewStyle().Foreground(th.Colors.TextMuted)

	var sb strings.Builder
	sb.WriteString(titleStyle.Width(width).Render(i18n.P(m.title)) + "\n")
	if m.description != "" {
		sb.WriteString(descStyle.Width(width).Render(i18n.P(m.description)) + "\n")
	}
	sb.WriteString("\n")

	yes := inactiveStyle.Render(i18n.P("Yes"))
	no := inactiveStyle.Render(i18n.P("No"))
	if m.value {
		yes = activeStyle.Render("> " + i18n.P("Yes"))
		no = inactiveStyle.Render("  " + i18n.P("No"))
	} else {
		yes = inactiveStyle.Render("  " + i18n.P("Yes"))
		no = activeStyle.Render("> " + i18n.P("No"))
	}
	sb.WriteString(yes + "  " + no + "\n")
	sb.WriteString("\n" + descStyle.Render(i18n.P("y/n: choose  enter: confirm  esc: back")))
	return sb.String()
}

// ---------------------------------------------------------------------------
// WizardModel — main BubbleTea model
// ---------------------------------------------------------------------------

// WizardModel is a BubbleTea model that implements the 5-step init wizard.
type WizardModel struct {
	step       wizardStep
	theme      *lobsterTheme.Theme
	result     WizardResult
	done       bool
	err        error
	resultPath string
	// width is the window's width from the last tea.WindowSizeMsg; 0 before the first.
	width int

	// Step 1: Agent packages
	agentSelect multiSelectModel

	// Step 2: Provider
	providerSelect singleSelectModel
	// accessNotice is shown above the provider list after an access request, until the next choice.
	accessNotice string
	// accessOpened: a browser was started for the access-request page.
	accessOpened bool
	// Omics-OS Cloud account question (between the provider and its key step).
	accountSelect singleSelectModel

	// Step 0: Language (only when askedLang)
	langSelect singleSelectModel
	askedLang  bool

	// Step 3: API key(s)
	apiKeyInputs   []textinput.Model
	apiKeyLabels   []string
	apiKeyFocusIdx int
	// Ollama model selection
	ollamaSelect   singleSelectModel
	ollamaCustom   textinput.Model
	ollamaIsCustom bool

	// Cloud provider model selection (shown after API key for non-Ollama)
	modelSelect   singleSelectModel
	modelCustom   textinput.Model
	modelIsCustom bool

	// OAuth browser login state (Omics-OS Cloud)
	oauthCancel    chan struct{}
	oauthWaiting   bool
	oauthAuthURL   string // full auth URL for fallback display
	oauthLastError string // last failure reason for display

	// Step 5: Optional keys
	optionalSub     optionalKeySubStep
	ncbiConfirm     confirmModel
	ncbiInput       textinput.Model
	smartStdConfirm confirmModel
	smartStdInput   textinput.Model
	askTyped        bool
	typedConfirm    confirmModel
	askLamin        bool
	laminConfirm    confirmModel
}

// NewWizardModel creates a WizardModel with the given theme and result path.
func NewWizardModel(themeName string, resultPath string) WizardModel {
	if themeName != "" {
		if err := lobsterTheme.SetTheme(themeName); err != nil {
			fmt.Fprintf(os.Stderr, "warning: %v\n", err)
		}
	}
	activeTheme := lobsterTheme.Current
	if activeTheme == nil {
		_ = lobsterTheme.SetTheme(lobsterTheme.AutoDetect())
		activeTheme = lobsterTheme.Current
	}

	m := WizardModel{
		step:       stepProvider,
		theme:      activeTheme,
		resultPath: resultPath,
	}

	m.agentSelect = buildAgentSelect(activeTheme)

	// Build provider single-select.
	m.providerSelect = singleSelectModel{
		title:       "LLM Provider",
		description: "Select the provider for Lobster AI.",
		items: []singleSelectItem{
			{label: "Omics-OS Cloud      -- Omics-OS Cloud account", value: providerOmicsOS},
			{label: "Anthropic (Claude)  -- Quick testing, development", value: providerAnthropic},
			{label: "AWS Bedrock         -- Production, enterprise use", value: providerBedrock},
			{label: "Ollama (Local)      -- Privacy, zero cost, offline", value: providerOllama},
			{label: "Ollama Cloud        -- Hosted models, requires API key", value: providerOllamaCloud},
			{label: "Google Gemini       -- Gemini models", value: providerGemini},
			{label: "Azure AI            -- Enterprise Azure deployments", value: providerAzure},
			{label: "OpenAI              -- GPT models", value: providerOpenAI},
			{label: "OpenRouter          -- 600+ models via one API key", value: providerOpenRouter},
			{label: "Nebius AI Studio    -- Open-weight models", value: providerNebius},
			{label: "TrustedRouter       -- Many models via one API key", value: providerTrustedRouter},
		},
	}

	if os.Getenv(askLangEnv) == "1" {
		m.askedLang = true
		m.step = stepLanguage
		cursor := 0
		for i, item := range initLanguages {
			if item.value == i18n.Current() {
				cursor = i
			}
		}
		m.langSelect = singleSelectModel{
			title:       "Language",
			description: "Choose the language for Lobster AI.",
			items:       initLanguages,
			cursor:      cursor,
			rawLabels:   true,
		}
	}

	return m
}

// buildAgentSelect builds the agent package list in the current language.
func buildAgentSelect(activeTheme *lobsterTheme.Theme) multiSelectModel {
	warningStyle := lipgloss.NewStyle().Foreground(activeTheme.Colors.Warning).Bold(true)
	var saved map[string]bool
	if env := os.Getenv(packagesEnv); env != "" {
		saved = map[string]bool{}
		for _, name := range strings.Split(env, ",") {
			saved[strings.TrimSpace(name)] = true
		}
	}
	items := make([]multiSelectItem, 0, len(initAgentPackages()))
	for _, pkg := range initAgentPackages() {
		selected := pkg.Default
		if saved != nil {
			selected = saved[pkg.Name]
		}
		agentCount := len(pkg.Agents)
		agentLabel := i18n.P("agents")
		if agentCount == 1 {
			agentLabel = i18n.P("agent")
		}
		label := fmt.Sprintf("%-24s %s (%d %s)", pkg.Name, pkg.Description, agentCount, agentLabel)
		if pkg.Experimental {
			label = label + warningStyle.Render(i18n.P(" [experimental]"))
		}
		items = append(items, multiSelectItem{
			label:    label,
			value:    pkg.Name,
			selected: selected,
		})
	}
	return multiSelectModel{
		title:       "Agent Packages",
		description: "Select the agent packages to install. Use space to toggle.",
		items:       items,
	}
}

func (m WizardModel) Init() tea.Cmd {
	return textinput.Blink
}

func (m WizardModel) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	if ws, ok := msg.(tea.WindowSizeMsg); ok {
		m.width = ws.Width
	}
	if km, ok := msg.(tea.KeyPressMsg); ok && km.String() == "ctrl+c" {
		if m.oauthWaiting {
			close(m.oauthCancel)
			m.oauthWaiting = false
		}
		model, cmd := m.cancel()
		stopped := model.(WizardModel)
		stopped.result.Interrupted = true // lobster init exits 130, not 1
		return stopped, cmd
	}
	switch m.step {
	case stepLanguage:
		return m.updateLanguage(msg)
	case stepAgentPackages:
		return m.updateAgentPackages(msg)
	case stepProvider:
		return m.updateProvider(msg)
	case stepOmicsAccount:
		return m.updateOmicsAccount(msg)
	case stepAccessRequest:
		return m.updateAccessRequest(msg)
	case stepAPIKey:
		return m.updateAPIKey(msg)
	case stepModelSelect:
		return m.updateModelSelect(msg)
	case stepOptionalKeys:
		return m.updateOptionalKeys(msg)
	case stepDone:
		return m, tea.Quit
	}
	return m, nil
}

func (m WizardModel) View() tea.View {
	var content string
	switch m.step {
	case stepLanguage:
		content = m.langSelect.View(m.theme, m.lineWidth())
	case stepAgentPackages:
		content = m.agentSelect.View(m.theme, m.lineWidth())
	case stepProvider:
		content = m.viewProvider()
	case stepOmicsAccount:
		content = m.accountSelect.View(m.theme, m.lineWidth())
	case stepAccessRequest:
		content = m.viewAccessRequest()
	case stepAPIKey:
		content = m.viewAPIKey()
	case stepModelSelect:
		content = m.viewModelSelect()
	case stepOptionalKeys:
		content = m.viewOptionalKeys()
	case stepDone:
		content = ""
	}
	return tea.NewView(content)
}

// ---------------------------------------------------------------------------
// Step 4: Agent packages (after provider/model)
// ---------------------------------------------------------------------------

func (m WizardModel) updateAgentPackages(msg tea.Msg) (tea.Model, tea.Cmd) {
	var done, cancelled bool
	m.agentSelect, done, cancelled = m.agentSelect.Update(msg)
	if cancelled {
		// Go back to model select if the provider has a model catalog, else API key.
		if len(modelsFor(m.result.Provider)) > 0 {
			m.step = stepModelSelect
		} else {
			m.step = stepAPIKey
			m.initAPIKeyStep()
		}
		return m, textinput.Blink
	}
	if done {
		m.result.Agents = nil // populated at output time
		m.initOptionalKeys()
		m.step = stepOptionalKeys
		return m, textinput.Blink
	}
	return m, nil
}

// ---------------------------------------------------------------------------
// Step 0: Language (first step when asked — cancel exits wizard)
// ---------------------------------------------------------------------------

func (m WizardModel) updateLanguage(msg tea.Msg) (tea.Model, tea.Cmd) {
	var value string
	var done, cancelled bool
	m.langSelect, value, done, cancelled = m.langSelect.Update(msg)
	if cancelled {
		return m.cancel()
	}
	if done {
		m.result.Lang = i18n.Set(value)
		// Agent labels are built once; rebuild them in the new language but
		// keep any selection the user already made.
		selected := map[string]bool{}
		for _, item := range m.agentSelect.items {
			selected[item.value] = item.selected
		}
		m.agentSelect = buildAgentSelect(m.theme)
		for i := range m.agentSelect.items {
			m.agentSelect.items[i].selected = selected[m.agentSelect.items[i].value]
		}
		m.step = stepProvider
		return m, nil
	}
	return m, nil
}

// ---------------------------------------------------------------------------
// Step 1: Provider (first step — cancel exits wizard)
// ---------------------------------------------------------------------------

func (m WizardModel) updateProvider(msg tea.Msg) (tea.Model, tea.Cmd) {
	var value string
	var done, cancelled bool
	m.providerSelect, value, done, cancelled = m.providerSelect.Update(msg)
	if cancelled {
		if m.askedLang {
			m.step = stepLanguage
			return m, nil
		}
		return m.cancel()
	}
	if done {
		m.accessNotice = ""
		if value == providerOmicsOS {
			// Ask first; the provider is saved only on "Yes".
			m.accountSelect = singleSelectModel{
				title: "Do you have an Omics-OS account?",
				items: []singleSelectItem{
					{label: "Yes, I have an account", value: answerHasAccount},
					{label: "No, request access", value: answerNoAccount},
				},
			}
			m.step = stepOmicsAccount
			return m, nil
		}
		return m.chooseProvider(value)
	}
	return m, nil
}

// chooseProvider records the provider and enters its key step.
func (m WizardModel) chooseProvider(value string) (tea.Model, tea.Cmd) {
	m.result.Provider = value
	// Reset OAuth state when provider actually changes.
	m.oauthWaiting = false
	m.oauthLastError = ""
	m.oauthAuthURL = ""
	m.result.OAuthAuthenticated = false
	m.initAPIKeyStep()
	m.step = stepAPIKey
	return m, textinput.Blink
}

// wrapWidth is the column width long text wraps to: the window's width less
// one column, at most accessNoticeWidth; accessNoticeWidth before the first
// window size message.
func (m WizardModel) wrapWidth() int {
	return proseWidth(m.lineWidth())
}

// lineWidth is the widest line the window shows whole: its width less one
// column; 0 before the first window size message.
func (m WizardModel) lineWidth() int {
	if m.width <= 1 {
		return 0
	}
	return m.width - 1
}

// proseWidth is the width text wraps to on lines of width columns (0: not
// known): at most accessNoticeWidth.
func proseWidth(width int) int {
	if width <= 0 || width > accessNoticeWidth {
		return accessNoticeWidth
	}
	return width
}

// hang renders text in style wrapped to width, its later lines indented by
// indent columns so they start under the first. The renderer cuts a line wider
// than the window. Width 0 (not known) leaves text on one line.
func hang(style lipgloss.Style, text string, indent, width int) string {
	if width-indent < 10 {
		return style.Render(text)
	}
	wrapped := style.Width(width - indent).Render(text)
	return strings.ReplaceAll(wrapped, "\n", "\n"+strings.Repeat(" ", indent))
}

func (m WizardModel) viewProvider() string {
	list := m.providerSelect.View(m.theme, m.lineWidth())
	if m.accessNotice == "" {
		return list
	}
	// The renderer cuts a line wider than the window, and this one holds the instruction
	// to choose another provider.
	notice := lipgloss.NewStyle().Foreground(m.theme.Colors.Accent2).Width(m.wrapWidth()).
		Render(i18n.P(m.accessNotice))
	return notice + "\n\n" + list
}

// ---------------------------------------------------------------------------
// Omics-OS Cloud account question
// ---------------------------------------------------------------------------

func (m WizardModel) updateOmicsAccount(msg tea.Msg) (tea.Model, tea.Cmd) {
	var value string
	var done, cancelled bool
	m.accountSelect, value, done, cancelled = m.accountSelect.Update(msg)
	if cancelled {
		m.step = stepProvider
		return m, nil
	}
	if !done {
		return m, nil
	}
	if value == answerHasAccount {
		return m.chooseProvider(providerOmicsOS)
	}
	// No: nothing is saved and nothing is sent. A failure to open only changes the
	// wording; the address stays on screen for the user to copy.
	m.accessOpened = browserOpen(accessRequestURL) == nil
	m.result.Provider = "" // the list comes back with nothing selected
	m.step = stepAccessRequest
	return m, nil
}

func (m WizardModel) viewAccessRequest() string {
	titleStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Primary).Bold(true)
	textStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Text)
	mutedStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.TextMuted)
	if !m.accessOpened {
		return titleStyle.Render(i18n.P("Open this link to request access:")) + "\n" +
			textStyle.Render(accessRequestURL) + "\n\n" +
			mutedStyle.Render(i18n.P("Press Enter when you have sent the request."))
	}
	return titleStyle.Render(i18n.P("Opening the access request page in your browser:")) + "\n" +
		textStyle.Render(accessRequestURL) + "\n\n" +
		mutedStyle.Render(i18n.P("If it does not open, copy the address into your browser.")) + "\n" +
		mutedStyle.Render(i18n.P("Press Enter when you have sent the request."))
}

func (m WizardModel) updateAccessRequest(msg tea.Msg) (tea.Model, tea.Cmd) {
	km, ok := msg.(tea.KeyPressMsg)
	if !ok {
		return m, nil
	}
	switch km.String() {
	case "enter":
		m.accessNotice = "When your request is approved, we'll email you. " +
			"Until then, choose a different provider to continue."
		m.step = stepProvider
	case "esc":
		m.step = stepOmicsAccount
	}
	return m, nil
}

// ---------------------------------------------------------------------------
// Step 2: API key(s)
// ---------------------------------------------------------------------------

func (m *WizardModel) initAPIKeyStep() {
	m.apiKeyInputs = nil
	m.apiKeyLabels = nil
	m.apiKeyFocusIdx = 0
	m.ollamaIsCustom = false

	switch m.result.Provider {
	case providerAnthropic:
		ti := newInput("sk-ant-...")
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"Anthropic API Key"}

	case providerBedrock:
		ti1 := newInput("AKIAIOSFODNN7EXAMPLE")
		ti1.Focus()
		ti2 := newInput("wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY")
		ti2.EchoMode = textinput.EchoPassword
		m.apiKeyInputs = []textinput.Model{ti1, ti2}
		m.apiKeyLabels = []string{"AWS Bedrock Access Key ID", "AWS Bedrock Secret Access Key"}

	case providerOllama:
		status := detectOllamaStatus()
		items := buildOllamaSelectItems(status)
		defaultChoice := resolveDefaultOllamaSelectChoice(items)
		m.ollamaSelect = singleSelectModel{
			title:       "Ollama Model",
			description: buildOllamaModelDescription(status),
			items:       items,
			cursor:      defaultChoice,
		}
		// Also prepare custom model input.
		ti := newInput(defaultOllamaModel)
		ti.Focus()
		m.ollamaCustom = ti

	case providerGemini:
		ti := newInput("AIzaSy...")
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"Google API Key"}

	case providerAzure:
		ti1 := newInput("https://your-resource.openai.azure.com/")
		ti1.Focus()
		ti2 := newInput("your-azure-api-key")
		ti2.EchoMode = textinput.EchoPassword
		m.apiKeyInputs = []textinput.Model{ti1, ti2}
		m.apiKeyLabels = []string{"Azure AI Endpoint URL", "Azure AI API Key"}

	case providerOpenAI:
		ti := newInput("sk-...")
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"OpenAI API Key"}

	case providerOpenRouter:
		ti := newInput("sk-or-...")
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"OpenRouter API Key"}

	case providerOllamaCloud:
		ti := newInput(i18n.P("API key from ollama.com/settings/keys"))
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"Ollama API Key"}

	case providerNebius:
		ti := newInput("your-nebius-api-key")
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"Nebius API Key"}

	case providerTrustedRouter:
		ti := newInput("sk-tr-...")
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"TrustedRouter API Key"}

	case providerOmicsOS:
		ti := newInput(i18n.P("Paste your API key from app.omics-os.com/account"))
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"Omics-OS API Key"}

	default:
		ti := textinput.New()
		ti.EchoMode = textinput.EchoPassword
		ti.Focus()
		m.apiKeyInputs = []textinput.Model{ti}
		m.apiKeyLabels = []string{"API Key"}
	}
}

func (m WizardModel) updateAPIKey(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.result.Provider == providerOllama {
		return m.updateOllamaKey(msg)
	}

	// Handle OAuth async messages when waiting for browser login.
	if m.oauthWaiting {
		switch msg := msg.(type) {
		case oauthSucceededMsg:
			m.oauthWaiting = false
			m.oauthLastError = ""
			close(m.oauthCancel)
			// Save credentials now (after UI accepts, not inside tea.Cmd).
			if err := saveOAuthCredentials(msg); err != nil {
				m.oauthLastError = i18n.P("Failed to save credentials: ") + err.Error()
				if len(m.apiKeyInputs) > 0 {
					m.apiKeyInputs[m.apiKeyFocusIdx].Focus()
				}
				return m, textinput.Blink
			}
			m.result.OAuthAuthenticated = true
			// Email is NOT in the browser callback — Python postprocessing
			// validates the token against the gateway and enriches credentials.
			m.advanceFromAPIKey()
			return m, nil
		case oauthFailedMsg:
			m.oauthWaiting = false
			close(m.oauthCancel)
			m.oauthLastError = msg.Reason
			// Refocus the text input for manual key paste.
			if len(m.apiKeyInputs) > 0 {
				m.apiKeyInputs[m.apiKeyFocusIdx].Focus()
			}
			return m, textinput.Blink
		case tea.KeyPressMsg:
			if msg.String() == "esc" {
				close(m.oauthCancel)
				m.oauthWaiting = false
				m.step = stepProvider
				return m, nil
			}
			return m, nil // Ignore other keys while waiting.
		default:
			return m, nil
		}
	}

	km, ok := msg.(tea.KeyPressMsg)
	if ok {
		switch km.String() {
		case "enter":
			if m.apiKeyFocusIdx < len(m.apiKeyInputs)-1 {
				m.apiKeyInputs[m.apiKeyFocusIdx].Blur()
				m.apiKeyFocusIdx++
				m.apiKeyInputs[m.apiKeyFocusIdx].Focus()
				return m, textinput.Blink
			}
			// Submit all inputs.
			m.collectAPIKeys()

			// Every field is required, as in the classic wizard: an empty key
			// finished a setup that cannot start a chat. For Omics-OS, empty
			// input must not start the separate npm client's device-login workflow.
			if empty := m.firstEmptyKey(); empty >= 0 {
				m.oauthLastError = i18n.P("Fill in this field to continue, or press esc to choose another provider.")
				if m.result.Provider == providerOmicsOS {
					m.oauthLastError = i18n.P("Omics-OS Cloud API key is required")
				}
				m.apiKeyInputs[m.apiKeyFocusIdx].Blur()
				m.apiKeyFocusIdx = empty
				m.apiKeyInputs[empty].Focus()
				return m, textinput.Blink
			}
			m.oauthLastError = ""

			m.advanceFromAPIKey()
			return m, textinput.Blink
		case "tab":
			if m.apiKeyFocusIdx < len(m.apiKeyInputs)-1 {
				m.apiKeyInputs[m.apiKeyFocusIdx].Blur()
				m.apiKeyFocusIdx++
				m.apiKeyInputs[m.apiKeyFocusIdx].Focus()
				return m, textinput.Blink
			}
		case "shift+tab":
			if m.apiKeyFocusIdx > 0 {
				m.apiKeyInputs[m.apiKeyFocusIdx].Blur()
				m.apiKeyFocusIdx--
				m.apiKeyInputs[m.apiKeyFocusIdx].Focus()
				return m, textinput.Blink
			}
		case "esc":
			m.step = stepProvider
			return m, nil
		}
	}

	// Forward to active input.
	var cmd tea.Cmd
	m.apiKeyInputs[m.apiKeyFocusIdx], cmd = m.apiKeyInputs[m.apiKeyFocusIdx].Update(msg)
	return m, cmd
}

// newInput is a text input wide enough for its whole placeholder: with no width
// set, an input shows only the placeholder's first character.
func newInput(placeholder string) textinput.Model {
	ti := textinput.New()
	ti.Placeholder = placeholder
	ti.SetWidth(max(lipgloss.Width(placeholder), 40))
	return ti
}

// firstEmptyKey is the first key field left empty, or -1.
func (m WizardModel) firstEmptyKey() int {
	for i, input := range m.apiKeyInputs {
		if strings.TrimSpace(input.Value()) == "" {
			return i
		}
	}
	return -1
}

func (m *WizardModel) collectAPIKeys() {
	switch m.result.Provider {
	case providerBedrock:
		m.result.APIKey = m.apiKeyInputs[0].Value()
		m.result.APIKeySecondary = m.apiKeyInputs[1].Value()
	case providerAzure:
		m.result.APIKeySecondary = m.apiKeyInputs[0].Value()
		m.result.APIKey = m.apiKeyInputs[1].Value()
	default:
		if len(m.apiKeyInputs) > 0 {
			m.result.APIKey = m.apiKeyInputs[0].Value()
		}
	}
}

func (m *WizardModel) advanceFromAPIKey() {
	// Show model selection for providers with a known model catalog.
	if models := modelsFor(m.result.Provider); len(models) > 0 {
		m.initModelSelectStep(models)
		m.step = stepModelSelect
		return
	}
	m.advanceFromModelSelect()
}

func (m *WizardModel) initModelSelectStep(models []modelChoice) {
	items := make([]singleSelectItem, 0, len(models)+1)
	defaultIdx := 0
	for i, model := range models {
		label := fmt.Sprintf("%-45s %s", model.Name, model.Description)
		items = append(items, singleSelectItem{label: label, value: model.Name})
		if model.IsDefault {
			defaultIdx = i
		}
	}
	items = append(items, singleSelectItem{
		label: "Other model (enter custom ID)",
		value: customModelSentinel,
	})
	m.modelSelect = singleSelectModel{
		title:       "Default Model",
		description: "Select the default model. You can change this later with /config model.",
		items:       items,
		cursor:      defaultIdx,
	}
	ti := newInput(models[defaultIdx].Name)
	ti.Focus()
	m.modelCustom = ti
	m.modelIsCustom = false
}

func (m *WizardModel) advanceFromModelSelect() {
	m.step = stepAgentPackages
}

func (m WizardModel) updateOllamaKey(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.ollamaIsCustom {
		// Custom model text input.
		km, ok := msg.(tea.KeyPressMsg)
		if ok {
			switch km.String() {
			case "enter":
				val := strings.TrimSpace(m.ollamaCustom.Value())
				if val == "" {
					val = defaultOllamaModel
				}
				m.result.OllamaModel = val
				m.advanceFromAPIKey()
				return m, textinput.Blink
			case "esc":
				m.ollamaIsCustom = false
				return m, nil
			}
		}
		var cmd tea.Cmd
		m.ollamaCustom, cmd = m.ollamaCustom.Update(msg)
		return m, cmd
	}

	var value string
	var done, cancelled bool
	m.ollamaSelect, value, done, cancelled = m.ollamaSelect.Update(msg)
	if cancelled {
		m.step = stepProvider
		return m, nil
	}
	if done {
		if value == customOllamaModel {
			m.ollamaIsCustom = true
			m.ollamaCustom.Focus()
			return m, textinput.Blink
		}
		m.result.OllamaModel = strings.TrimSpace(value)
		m.advanceFromAPIKey()
		return m, textinput.Blink
	}
	return m, nil
}

// ---------------------------------------------------------------------------
// Step 3b: Model selection (non-Ollama providers)
// ---------------------------------------------------------------------------

func (m WizardModel) updateModelSelect(msg tea.Msg) (tea.Model, tea.Cmd) {
	if m.modelIsCustom {
		km, ok := msg.(tea.KeyPressMsg)
		if ok {
			switch km.String() {
			case "enter":
				val := strings.TrimSpace(m.modelCustom.Value())
				if val != "" {
					m.result.ModelID = val
				}
				m.advanceFromModelSelect()
				return m, textinput.Blink
			case "esc":
				m.modelIsCustom = false
				return m, nil
			}
		}
		var cmd tea.Cmd
		m.modelCustom, cmd = m.modelCustom.Update(msg)
		return m, cmd
	}

	var value string
	var done, cancelled bool
	m.modelSelect, value, done, cancelled = m.modelSelect.Update(msg)
	if cancelled {
		m.step = stepAPIKey
		return m, nil
	}
	if done {
		if value == customModelSentinel {
			m.modelIsCustom = true
			m.modelCustom.Focus()
			return m, textinput.Blink
		}
		m.result.ModelID = strings.TrimSpace(value)
		m.advanceFromModelSelect()
		return m, textinput.Blink
	}
	return m, nil
}

func (m WizardModel) viewModelSelect() string {
	if m.modelIsCustom {
		titleStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Primary).Bold(true)
		descStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.TextMuted)
		var sb strings.Builder
		sb.WriteString(titleStyle.Render(i18n.P("Custom Model ID")) + "\n")
		sb.WriteString(descStyle.Width(m.wrapWidth()).Render(i18n.P("Enter the model ID exactly as your provider expects it.")) + "\n\n")
		sb.WriteString(m.modelCustom.View() + "\n")
		sb.WriteString("\n" + descStyle.Render(i18n.P("enter: confirm  esc: back")))
		return sb.String()
	}
	return m.modelSelect.View(m.theme, m.lineWidth())
}

func (m WizardModel) viewAPIKey() string {
	if m.oauthWaiting {
		titleStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Primary).Bold(true)
		descStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.TextMuted)
		accentStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Accent2)
		var sb strings.Builder
		sb.WriteString(titleStyle.Render(i18n.P("Omics-OS Cloud Login")) + "\n\n")
		sb.WriteString(accentStyle.Render("◐") + " " + i18n.P("Waiting for browser login...") + "\n\n")
		if m.oauthAuthURL != "" {
			sb.WriteString(descStyle.Render(i18n.P("If the browser didn't open, visit:")) + "\n")
			sb.WriteString(descStyle.Render(m.oauthAuthURL) + "\n\n")
		}
		sb.WriteString(descStyle.Render(i18n.P("esc: cancel")))
		return sb.String()
	}

	if m.result.Provider == providerOllama {
		if m.ollamaIsCustom {
			titleStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Primary).Bold(true)
			descStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.TextMuted)
			var sb strings.Builder
			sb.WriteString(titleStyle.Render(i18n.P("Custom Ollama Model")) + "\n")
			sb.WriteString(descStyle.Width(m.wrapWidth()).Render(i18n.P("Type the model name exactly as it appears in `ollama list` or `ollama pull`.")) + "\n\n")
			sb.WriteString(m.ollamaCustom.View() + "\n")
			sb.WriteString("\n" + descStyle.Render(i18n.P("enter: confirm  esc: back")))
			return sb.String()
		}
		return m.ollamaSelect.View(m.theme, m.lineWidth())
	}

	titleStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Primary).Bold(true)
	descStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.TextMuted)
	labelStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Accent2)
	focusIndicator := lipgloss.NewStyle().Foreground(m.theme.Colors.Success)

	var sb strings.Builder
	sb.WriteString(titleStyle.Render(i18n.P("API Keys")) + "\n")

	descStyle = descStyle.Width(m.wrapWidth())
	if m.result.Provider == providerOmicsOS {
		sb.WriteString(descStyle.Render(i18n.P("Create an API key at https://app.omics-os.com/account")) + "\n")
		sb.WriteString(descStyle.Render(i18n.P("Alternative npm Cloud client: npm install -g @omics-os/cli && omics-os login --device")) + "\n")
		sb.WriteString(descStyle.Render(i18n.P("Python uses OMICS_OS_API_KEY; configure it separately. The key is saved, not checked.")) + "\n")
	}
	if m.oauthLastError != "" {
		warnStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Warning).Width(m.wrapWidth())
		sb.WriteString(warnStyle.Render(m.oauthLastError) + "\n")
	}
	sb.WriteString("\n")

	for i, label := range m.apiKeyLabels {
		indicator := "  "
		if i == m.apiKeyFocusIdx {
			indicator = focusIndicator.Render("> ")
		}
		sb.WriteString(indicator + labelStyle.Render(i18n.P(label)) + "\n")
		sb.WriteString("  " + m.apiKeyInputs[i].View() + "\n\n")
	}

	sb.WriteString(descStyle.Render(i18n.P("enter: confirm  tab: next field  esc: back")))
	return sb.String()
}

// ---------------------------------------------------------------------------
// Step 5: Optional keys
// ---------------------------------------------------------------------------

func (m *WizardModel) initOptionalKeys() {
	m.optionalSub = subStepNCBIConfirm
	m.ncbiConfirm = confirmModel{
		title:       "NCBI API Key",
		description: "Add an NCBI API key for enhanced PubMed / literature search? (Recommended for heavy use)",
		value:       false,
	}
	ti := newInput("your-ncbi-api-key")
	ti.EchoMode = textinput.EchoPassword
	m.ncbiInput = ti

	// Smart standardization default depends on selected agents.
	selectedPackages := m.agentSelect.Selected()
	selectedAgents := expandSelectedPackages(selectedPackages)
	beneficiaries := getSmartStandardizationBeneficiaries(selectedAgents)
	desc := i18n.P("Map biomedical terms to ontology concepts with OpenAI embeddings + ChromaDB.")
	if len(beneficiaries) > 0 {
		desc = desc + fmt.Sprintf(i18n.P(" Helpful for %s."), strings.Join(beneficiaries, ", "))
	}
	m.smartStdConfirm = confirmModel{
		title:       "Smart Standardization",
		description: desc,
		value:       false,
	}
	ti3 := newInput("sk-...")
	ti3.EchoMode = textinput.EchoPassword
	m.smartStdInput = ti3

	if v := os.Getenv(typedQuestionsEnv); v == "0" || v == "1" {
		m.askTyped = true
		m.typedConfirm = confirmModel{title: typedQuestionsPrompt, description: typedQuestionsText, value: v == "1"}
	}
	if v := os.Getenv(laminEnv); v == "0" || v == "1" {
		m.askLamin = true
		m.laminConfirm = confirmModel{title: laminTitle, description: laminText, value: v == "1"}
	}
}

// afterSmartStd asks the typed-questions and LaminDB questions Python asked for,
// in that order, else finishes.
func (m WizardModel) afterSmartStd() (tea.Model, tea.Cmd) {
	if m.askTyped {
		m.optionalSub = subStepTypedQuestionsConfirm
		return m, nil
	}
	return m.afterTypedQuestions()
}

func (m WizardModel) afterTypedQuestions() (tea.Model, tea.Cmd) {
	if m.askLamin {
		m.optionalSub = subStepLaminConfirm
		return m, nil
	}
	return m.finishWizard()
}

func (m WizardModel) updateOptionalKeys(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch m.optionalSub {
	case subStepNCBIConfirm:
		var done, cancelled bool
		m.ncbiConfirm, done, cancelled = m.ncbiConfirm.Update(msg)
		if cancelled {
			// Go back to agent packages (the step immediately before optional keys).
			m.step = stepAgentPackages
			return m, textinput.Blink
		}
		if done {
			if m.ncbiConfirm.value {
				m.optionalSub = subStepNCBIKey
				m.ncbiInput.Focus()
				return m, textinput.Blink
			}
			m.optionalSub = subStepSmartStdConfirm
		}
		return m, nil

	case subStepNCBIKey:
		km, ok := msg.(tea.KeyPressMsg)
		if ok {
			switch km.String() {
			case "enter":
				m.result.NCBIKey = m.ncbiInput.Value()
				m.optionalSub = subStepSmartStdConfirm
				return m, nil
			case "esc":
				m.optionalSub = subStepNCBIConfirm
				return m, nil
			}
		}
		var cmd tea.Cmd
		m.ncbiInput, cmd = m.ncbiInput.Update(msg)
		return m, cmd

	case subStepSmartStdConfirm:
		var done, cancelled bool
		m.smartStdConfirm, done, cancelled = m.smartStdConfirm.Update(msg)
		if cancelled {
			m.optionalSub = subStepNCBIConfirm
			return m, nil
		}
		if done {
			m.result.SmartStandardizationEnabled = m.smartStdConfirm.value
			if m.smartStdConfirm.value {
				// Check if we already have an OpenAI key.
				switch {
				case m.result.Provider == providerOpenAI:
					m.result.SmartStandardizationOpenAIKey = strings.TrimSpace(m.result.APIKey)
					return m.afterSmartStd()
				case strings.TrimSpace(os.Getenv("OPENAI_API_KEY")) != "":
					m.result.SmartStandardizationOpenAIKey = strings.TrimSpace(os.Getenv("OPENAI_API_KEY"))
					return m.afterSmartStd()
				default:
					m.optionalSub = subStepSmartStdKey
					m.smartStdInput.Focus()
					return m, textinput.Blink
				}
			}
			return m.afterSmartStd()
		}
		return m, nil

	case subStepSmartStdKey:
		km, ok := msg.(tea.KeyPressMsg)
		if ok {
			switch km.String() {
			case "enter":
				val := strings.TrimSpace(m.smartStdInput.Value())
				if val == "" {
					return m, nil // require non-empty
				}
				m.result.SmartStandardizationOpenAIKey = val
				return m.afterSmartStd()
			case "esc":
				m.optionalSub = subStepSmartStdConfirm
				return m, nil
			}
		}
		var cmd tea.Cmd
		m.smartStdInput, cmd = m.smartStdInput.Update(msg)
		return m, cmd

	case subStepTypedQuestionsConfirm:
		var done, cancelled bool
		m.typedConfirm, done, cancelled = m.typedConfirm.Update(msg)
		if cancelled {
			m.optionalSub = subStepSmartStdConfirm
			return m, nil
		}
		if done {
			use := m.typedConfirm.value
			m.result.TypedQuestions = &use
			return m.afterTypedQuestions()
		}
		return m, nil

	case subStepLaminConfirm:
		var done, cancelled bool
		m.laminConfirm, done, cancelled = m.laminConfirm.Update(msg)
		if cancelled {
			if m.askTyped {
				m.optionalSub = subStepTypedQuestionsConfirm
			} else {
				m.optionalSub = subStepSmartStdConfirm
			}
			return m, nil
		}
		if done {
			keep := m.laminConfirm.value
			m.result.LaminEnabled = &keep
			return m.finishWizard()
		}
		return m, nil
	}

	return m, nil
}

func (m WizardModel) viewOptionalKeys() string {
	switch m.optionalSub {
	case subStepNCBIConfirm:
		return m.ncbiConfirm.View(m.theme, m.wrapWidth())
	case subStepNCBIKey:
		return m.viewTextInput("NCBI API Key", "Your NCBI API key. Find it at ncbi.nlm.nih.gov/account/settings.", m.ncbiInput)
	case subStepSmartStdConfirm:
		return m.smartStdConfirm.View(m.theme, m.wrapWidth())
	case subStepSmartStdKey:
		return m.viewTextInput("OpenAI API Key for Embeddings", "Required for Smart Standardization / vector search.", m.smartStdInput)
	case subStepTypedQuestionsConfirm:
		return m.typedConfirm.View(m.theme, m.wrapWidth())
	case subStepLaminConfirm:
		return m.laminConfirm.View(m.theme, m.wrapWidth())
	}
	return ""
}

func (m WizardModel) viewTextInput(title, desc string, ti textinput.Model) string {
	titleStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.Primary).Bold(true)
	descStyle := lipgloss.NewStyle().Foreground(m.theme.Colors.TextMuted)
	var sb strings.Builder
	sb.WriteString(titleStyle.Render(i18n.P(title)) + "\n")
	sb.WriteString(descStyle.Width(m.wrapWidth()).Render(i18n.P(desc)) + "\n\n")
	sb.WriteString(ti.View() + "\n")
	sb.WriteString("\n" + descStyle.Render(i18n.P("enter: confirm  esc: back")))
	return sb.String()
}

// ---------------------------------------------------------------------------
// Finish / Cancel
// ---------------------------------------------------------------------------

func (m WizardModel) finishWizard() (tea.Model, tea.Cmd) {
	// Expand selected packages to agent names.
	selectedPackages := m.agentSelect.Selected()
	m.result.Agents = expandSelectedPackages(selectedPackages)
	m.result.OllamaModel = strings.TrimSpace(m.result.OllamaModel)
	// For Ollama, copy OllamaModel to ModelID so Python has one field to check.
	if m.result.Provider == providerOllama && m.result.ModelID == "" && m.result.OllamaModel != "" {
		m.result.ModelID = m.result.OllamaModel
	}
	m.result.Cancelled = false
	m.done = true
	m.step = stepDone
	return m, tea.Quit
}

func (m WizardModel) cancel() (tea.Model, tea.Cmd) {
	m.result = WizardResult{Cancelled: true}
	m.done = true
	m.err = fmt.Errorf("cancelled")
	m.step = stepDone
	return m, tea.Quit
}

// Result returns the wizard result and error after the program finishes.
func (m WizardModel) Result() (WizardResult, error) {
	return m.result, m.err
}

// ---------------------------------------------------------------------------
// Run — public entry point
// ---------------------------------------------------------------------------

// Run launches the init wizard with the given theme name.
// Pass an empty string or "lobster-dark" to use the default dark theme.
// On successful completion it writes a JSON result to stdout or resultPath and returns nil.
// On cancellation it writes {"cancelled":true} and returns a non-nil sentinel.
func Run(themeName string, resultPath string) error {
	model := NewWizardModel(themeName, resultPath)

	p := tea.NewProgram(model)
	finalModel, err := p.Run()
	if err != nil {
		return fmt.Errorf("wizard: %w", err)
	}

	wm, ok := finalModel.(WizardModel)
	if !ok {
		return fmt.Errorf("wizard: unexpected model type")
	}

	result, wizErr := wm.Result()
	return writeResult(result, resultPath, wizErr)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

func expandSelectedPackages(selectedPackages []string) []string {
	seen := map[string]bool{}
	expanded := make([]string, 0, len(selectedPackages))

	for _, selected := range selectedPackages {
		selected = strings.TrimSpace(selected)
		if selected == "" {
			continue
		}

		matchedPackage := false
		for _, pkg := range initAgentPackages() {
			if pkg.Name != selected {
				continue
			}
			for _, agent := range pkg.Agents {
				if !seen[agent] {
					expanded = append(expanded, agent)
					seen[agent] = true
				}
			}
			matchedPackage = true
			break
		}
		if matchedPackage {
			continue
		}
		if !seen[selected] {
			expanded = append(expanded, selected)
			seen[selected] = true
		}
	}

	return expanded
}

func getSmartStandardizationBeneficiaries(selectedAgents []string) []string {
	beneficiaries := make([]string, 0, len(selectedAgents))
	for _, agent := range selectedAgents {
		label, ok := smartStandardizationAgentLabels[agent]
		if ok {
			beneficiaries = append(beneficiaries, i18n.P(label))
		}
	}
	return beneficiaries
}

func detectOllamaStatus() ollamaStatus {
	status := ollamaStatus{}

	versionResult, err := exec.Command("ollama", "--version").Output()
	if err != nil {
		return status
	}

	status.Installed = true
	versionText := strings.TrimSpace(string(versionResult))
	if versionText != "" {
		parts := strings.Fields(versionText)
		if len(parts) > 0 {
			status.Version = parts[len(parts)-1]
		}
	}

	listOutput, err := exec.Command("ollama", "list").Output()
	if err != nil {
		return status
	}

	status.Running = true
	for _, line := range strings.Split(string(listOutput), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "NAME") {
			continue
		}
		fields := strings.Fields(line)
		if len(fields) == 0 {
			continue
		}
		status.Models = append(status.Models, fields[0])
	}

	return status
}

func buildOllamaSelectItems(status ollamaStatus) []singleSelectItem {
	items := make([]singleSelectItem, 0, len(status.Models)+len(curatedOllamaModels())+1)
	seen := map[string]bool{}

	for _, model := range status.Models {
		model = strings.TrimSpace(model)
		if model == "" || seen[model] {
			continue
		}
		items = append(items, singleSelectItem{
			label: fmt.Sprintf(i18n.P("%-20s detected locally"), model),
			value: model,
		})
		seen[model] = true
	}

	for _, model := range curatedOllamaModels() {
		if seen[model.Name] {
			continue
		}
		items = append(items, singleSelectItem{
			label: fmt.Sprintf("%-20s %s", model.Name, model.Description),
			value: model.Name,
		})
		seen[model.Name] = true
	}

	items = append(items, singleSelectItem{
		label: "Other model          Type a custom model name",
		value: customOllamaModel,
	})
	return items
}

func resolveDefaultOllamaSelectChoice(items []singleSelectItem) int {
	for i, item := range items {
		if item.value == defaultOllamaModel {
			return i
		}
	}
	return 0
}

func buildOllamaModelDescription(status ollamaStatus) string {
	switch {
	case !status.Installed:
		return "Ollama is not installed yet. Install it from https://ollama.com/download or `curl -fsSL https://ollama.com/install.sh | sh`, then pick a model now or later."
	case !status.Running:
		return "Ollama is installed but not running. Start it with `ollama serve`. You can still save a preferred model now."
	case len(status.Models) > 0 && status.Version != "":
		return fmt.Sprintf(i18n.P("Detected %d local model(s) on Ollama %s. Local models appear first, followed by curated defaults."), len(status.Models), status.Version)
	case len(status.Models) > 0:
		return fmt.Sprintf(i18n.P("Detected %d local model(s). Local models appear first, followed by curated defaults."), len(status.Models))
	default:
		return "No local models were detected yet. Curated models are listed first, plus an option to type another model."
	}
}

// writeResult serialises result to stdout or a result file as compact JSON.
func writeResult(r WizardResult, resultPath string, wizErr error) error {
	writer := os.Stdout
	if resultPath != "" {
		file, err := os.Create(resultPath)
		if err != nil {
			return fmt.Errorf("open result file: %w", err)
		}
		defer file.Close()
		writer = file
	}

	enc := json.NewEncoder(writer)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(r); err != nil {
		return fmt.Errorf("write result: %w", err)
	}
	return wizErr
}
