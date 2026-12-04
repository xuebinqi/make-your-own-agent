package agent

import (
	"context"
	"errors"
	"io"
	"net/http"
	"testing"
	"time"

	"github.com/anthropics/anthropic-sdk-go"
)

func apiErr(status int) error {
	return &anthropic.Error{StatusCode: status, Response: &http.Response{Header: http.Header{}}}
}

// shortBackoff shortens the retry delay so tests run fast.
func shortBackoff(t *testing.T) {
	t.Helper()
	orig := apiBackoff
	apiBackoff = func(int) time.Duration { return time.Millisecond }
	t.Cleanup(func() { apiBackoff = orig })
}

func TestRetryableAPIError(t *testing.T) {
	cases := []struct {
		err  error
		want bool
	}{
		{apiErr(429), true},
		{apiErr(500), true},
		{apiErr(503), true},
		{apiErr(408), true},
		{apiErr(400), false},
		{apiErr(401), false},
		{apiErr(404), false},
		{errors.New("connection reset by peer"), true},
		{errors.New("EOF"), true},
	}
	for _, c := range cases {
		if got := retryableAPIError(c.err); got != c.want {
			t.Errorf("retryableAPIError(%v) = %v, want %v", c.err, got, c.want)
		}
	}
}

func TestWithRetrySucceedsAfterTransient(t *testing.T) {
	shortBackoff(t)
	attempts := 0
	v, err := withRetry(context.Background(), io.Discard, func() (string, error) {
		attempts++
		if attempts < 3 {
			return "", errors.New("connection reset")
		}
		return "ok", nil
	})
	if err != nil || v != "ok" || attempts != 3 {
		t.Fatalf("v=%q err=%v attempts=%d, want ok on attempt 3", v, err, attempts)
	}
}

func TestWithRetryGivesUp(t *testing.T) {
	shortBackoff(t)
	attempts := 0
	_, err := withRetry(context.Background(), io.Discard, func() (int, error) {
		attempts++
		return 0, errors.New("EOF")
	})
	if err == nil || attempts != maxAPIAttempts {
		t.Fatalf("err=%v attempts=%d, want %d attempts then error", err, attempts, maxAPIAttempts)
	}
}

func TestWithRetryNonRetryable(t *testing.T) {
	attempts := 0
	_, err := withRetry(context.Background(), io.Discard, func() (int, error) {
		attempts++
		return 0, apiErr(400)
	})
	if err == nil || attempts != 1 {
		t.Fatalf("err=%v attempts=%d, want immediate fail on 400", err, attempts)
	}
}

func TestWithRetryAbortedContext(t *testing.T) {
	shortBackoff(t)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	attempts := 0
	_, err := withRetry(ctx, io.Discard, func() (int, error) {
		attempts++
		return 0, errors.New("EOF")
	})
	if err == nil || attempts != 1 {
		t.Fatalf("err=%v attempts=%d, want no retries after abort", err, attempts)
	}
}

func TestRetryDelayHonorsRetryAfter(t *testing.T) {
	err := &anthropic.Error{
		StatusCode: 429,
		Response: &http.Response{Header: http.Header{
			"Retry-After": []string{"7"},
		}},
	}
	if got := retryDelayFor(err, 1); got != 7*time.Second {
		t.Errorf("retryDelayFor = %v, want 7s from Retry-After", got)
	}
}

func TestBackoffBounds(t *testing.T) {
	for attempt := 1; attempt <= 4; attempt++ {
		base := time.Duration(1<<(attempt-1)) * time.Second
		if base > 10*time.Second {
			base = 10 * time.Second
		}
		d := defaultBackoff(attempt)
		if d < base || d > base+base/2 {
			t.Errorf("defaultBackoff(%d) = %v, want within [%v, %v]", attempt, d, base, base+base/2)
		}
	}
}
