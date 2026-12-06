package biocomp

import (
	"regexp"
	"testing"

	"github.com/charmbracelet/x/ansi"
	"github.com/the-omics-os/lobster-tui/internal/i18n"
)

// hinterStub is a component that gives its own instruction.
type hinterStub struct {
	stubComponent
	hint string
}

func (h *hinterStub) Hint() string { return h.hint }

var (
	// hintKeyNames are the key names an instruction keeps in English.
	hintKeyNames = regexp.MustCompile(`enter|esc|shift|tab|ctrl\+s`)
	englishWord  = regexp.MustCompile(`[A-Za-z]{2,}`)
)

func TestTheInstructionLineReadsInChinese(t *testing.T) {
	t.Cleanup(func() { i18n.Set("en") })
	i18n.Set("zh")

	// Screens that were fully Chinese before they got an instruction line.
	for _, name := range []string{"threshold_slider", "text_input", "confirm", "select", "bioselect", "cell_type_selector"} {
		guide := ansi.Strip(Guide(&stubComponent{name: name}, 80, 40))
		if guide == "" {
			t.Fatalf("%s: no instruction line", name)
		}
		if word := englishWord.FindString(hintKeyNames.ReplaceAllString(guide, "")); word != "" {
			t.Errorf("%s: instruction %q has the English word %q", name, guide, word)
		}
	}

	hints := []string{
		HintPickOne, HintPickEach, HintPlate, HintReason, HintSlider, HintText, HintYesNo,
		HintDashboard, HintDashboardDone, HintReview, HintSuggested, HintBrowse, HintRegion,
		HintPickSome(2, 2), HintPickSome(0, 3), HintPickSome(1, 3),
	}
	for _, hint := range hints {
		got := HintFor(&hinterStub{stubComponent: stubComponent{name: "choice"}, hint: hint})
		if word := englishWord.FindString(hintKeyNames.ReplaceAllString(got, "")); word != "" {
			t.Errorf("instruction %q has the English word %q", got, word)
		}
	}
}
