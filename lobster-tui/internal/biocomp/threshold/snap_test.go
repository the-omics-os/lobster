package threshold

import (
	"testing"

	tea "charm.land/bubbletea/v2"
)

// A 0.50-0.99 slider with a 0.01 step lands on 0.75 exactly, and steps
// never drift.
func TestValuesLandOnTheStepGrid(t *testing.T) {
	c := &ThresholdSliderComponent{}
	if err := c.Init([]byte(`{"label": "Cutoff", "min": 0.5, "max": 0.99, "step": 0.01, "default": 0.5}`)); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 25; i++ {
		c.HandleMsg(tea.KeyPressMsg{Code: tea.KeyRight})
	}
	if c.value != 0.75 {
		t.Fatalf("value = %v, want 0.75", c.value)
	}
	r, _ := c.HandleMsg(tea.KeyPressMsg{Code: tea.KeyEnter})
	if r == nil || r.Data["value"] != 0.75 {
		t.Fatalf("reply = %+v", r)
	}
}

// The proposed value is shown and sent as it was proposed, with or without a
// step in the payload (the mapper and older engines send none).
func TestTheProposedValueIsNeverMoved(t *testing.T) {
	for _, tc := range []struct {
		payload string
		want    float64
	}{
		{`{"min": 0, "max": 100, "default": 12.5}`, 12.5},
		{`{"min": 0, "max": 2000000, "default": 500}`, 500},
		{`{"min": 0, "max": 1, "step": 0.3, "default": 1}`, 1},
		{`{"min": 0.5, "max": 0.99, "step": 0.01, "default": 0.7531}`, 0.7531},
	} {
		c := &ThresholdSliderComponent{}
		if err := c.Init([]byte(tc.payload)); err != nil {
			t.Fatal(err)
		}
		if got := c.Draft()["value"]; got != tc.want {
			t.Errorf("%s: shown %v, want %v", tc.payload, got, tc.want)
		}
		r, _ := c.HandleMsg(tea.KeyPressMsg{Code: tea.KeyEnter})
		if r == nil || r.Data["value"] != tc.want {
			t.Errorf("%s: sent %+v, want %v", tc.payload, r, tc.want)
		}
	}
}

// Both ends stay reachable when the range is not a whole number of steps.
func TestMinAndMaxStayReachable(t *testing.T) {
	c := &ThresholdSliderComponent{}
	if err := c.Init([]byte(`{"min": 0, "max": 1, "step": 0.3, "default": 0.5}`)); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 5; i++ {
		c.HandleMsg(tea.KeyPressMsg{Code: tea.KeyRight})
	}
	if c.value != 1 {
		t.Fatalf("after 5 steps right: %v, want the max 1", c.value)
	}
	for i := 0; i < 5; i++ {
		c.HandleMsg(tea.KeyPressMsg{Code: tea.KeyLeft})
	}
	if c.value != 0 {
		t.Fatalf("after 5 steps left: %v, want the min 0", c.value)
	}
}
