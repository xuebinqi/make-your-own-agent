// Transient-failure handling for model API calls: retries with
// exponential backoff (honoring Retry-After on rate limits) plus a
// client-side concurrency cap that protects the token quota when many
// sessions generate at once.
package agent

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/anthropics/anthropic-sdk-go"

	"make-your-own-agent/internal/logging"
)

// maxAPIAttempts caps total attempts (the initial call plus retries) for
// one model request.
const maxAPIAttempts = 4

// maxConcurrentCalls bounds in-flight model calls across all sessions.
const maxConcurrentCalls = 4

// apiBackoff is a var so tests can shorten it: 1s, 2s, 4s… plus up to 50%
// jitter, capped at 10s.
var apiBackoff = defaultBackoff

func defaultBackoff(attempt int) time.Duration {
	base := time.Duration(1<<(attempt-1)) * time.Second
	if base > 10*time.Second {
		base = 10 * time.Second
	}
	return base + time.Duration(rand.Int63n(int64(base)/2))
}

// retryDelayFor consults Retry-After for rate limits, else backs off.
func retryDelayFor(err error, attempt int) time.Duration {
	var apiErr *anthropic.Error
	if errors.As(err, &apiErr) && apiErr.Response != nil &&
		apiErr.StatusCode == http.StatusTooManyRequests {
		if ra := apiErr.Response.Header.Get("Retry-After"); ra != "" {
			if secs, perr := strconv.Atoi(ra); perr == nil && secs > 0 && secs <= 60 {
				return time.Duration(secs) * time.Second
			}
		}
	}
	return apiBackoff(attempt)
}

// retryableAPIError reports whether err is a transient failure worth
// retrying: rate limits, timeouts and server errors, plus any
// network-level error; validation and auth failures are not.
func retryableAPIError(err error) bool {
	var apiErr *anthropic.Error
	if errors.As(err, &apiErr) {
		return apiErr.StatusCode == http.StatusTooManyRequests ||
			apiErr.StatusCode == http.StatusRequestTimeout ||
			apiErr.StatusCode >= 500
	}
	// Not an API error: connection reset, EOF, DNS… typically transient.
	return true
}

// withRetry runs fn until success, a non-retryable error, an aborted
// context, or maxAPIAttempts; retries back off exponentially and honor
// Retry-After. Progress notices go to w, the turn's output stream.
func withRetry[T any](ctx context.Context, w io.Writer, fn func() (T, error)) (T, error) {
	var zero T
	for attempt := 1; ; attempt++ {
		v, err := fn()
		if err == nil {
			return v, nil
		}
		if ctx.Err() != nil || !retryableAPIError(err) || attempt >= maxAPIAttempts {
			return zero, err
		}
		delay := retryDelayFor(err, attempt)
		logging.Warnf("API call failed (attempt %d/%d): %v — retrying in %v", attempt, maxAPIAttempts, err, delay)
		fmt.Fprintf(w, "\u001b[33m(API 波动：%s — %v 后自动重试 %d/%d)\u001b[0m\n", shortErr(err), delay, attempt+1, maxAPIAttempts)
		select {
		case <-time.After(delay):
		case <-ctx.Done():
			return zero, err
		}
	}
}

// shortErr keeps retry notices readable: first line, ≤120 chars.
func shortErr(err error) string {
	msg := err.Error()
	if i := strings.IndexByte(msg, '\n'); i >= 0 {
		msg = msg[:i]
	}
	if len(msg) > 120 {
		msg = msg[:120] + "..."
	}
	return msg
}
