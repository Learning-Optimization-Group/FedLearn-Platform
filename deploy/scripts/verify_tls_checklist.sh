#!/usr/bin/env bash
# =============================================================================
# FedLearn TLS Verification Checklist (deploy/TLS.md)
# =============================================================================
# Verifies all four live-host items documented in deploy/TLS.md:
#   [1] Edge TLS certificate issuance, chain, SAN, and expiry
#   [2] HTTPS (:443) + HSTS headers + HTTP->HTTPS redirect + wss:// upgrade (/ws-logs)
#   [3] Certbot renewal dry-run and systemd certbot.timer state
#   [4] FL gRPC TLS boundary handshake (:50000-50010) and server cert inspection
#
# Modes:
#   ./deploy/scripts/verify_tls_checklist.sh --dry-run
#   ./deploy/scripts/verify_tls_checklist.sh --host fedlearn.example.org
#   ./deploy/scripts/verify_tls_checklist.sh --host fedlearn.example.org --ssh ubuntu@1.2.3.4 --grpc-port 50000
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

HOST=""
GRPC_PORT="50000"
SSH_TARGET=""
NGINX_CONF="$REPO_ROOT/deploy/nginx/fedlearn.conf"
DRY_RUN=false
PASS_COUNT=0
WARN_COUNT=0
FAIL_COUNT=0

usage() {
    cat <<'EOF'
Usage: verify_tls_checklist.sh [OPTIONS]

Options:
  --host <domain>       Target public domain for live TLS/HTTPS/WSS/gRPC probes.
                        If omitted, defaults safely to --dry-run local validation.
  --grpc-port <port>    FL server gRPC TLS port to probe (default: 50000).
  --ssh <user@host>     Optional SSH target to inspect certbot.timer, renewal dry-run,
                        and /etc/fedlearn/grpc/server.crt on the host itself.
  --nginx-conf <path>   Path to nginx template (default: deploy/nginx/fedlearn.conf).
  --dry-run             Validate local config/tooling and print the 4-check plan
                        without performing live network connections.
  -h, --help            Show this help text.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --host|--domain)
            [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires an argument" >&2; exit 2; }
            HOST="$2"
            shift 2
            ;;
        --grpc-port)
            [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires an argument" >&2; exit 2; }
            GRPC_PORT="$2"
            shift 2
            ;;
        --ssh)
            [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires an argument" >&2; exit 2; }
            SSH_TARGET="$2"
            shift 2
            ;;
        --nginx-conf)
            [[ $# -ge 2 ]] || { echo "[ERROR] $1 requires an argument" >&2; exit 2; }
            NGINX_CONF="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -z "$HOST" ]]; then
    DRY_RUN=true
fi

log_pass() {
    PASS_COUNT=$((PASS_COUNT + 1))
    printf '  [PASS] %s\n' "$1"
}

log_warn() {
    WARN_COUNT=$((WARN_COUNT + 1))
    printf '  [WARN] %s\n' "$1"
}

log_fail() {
    FAIL_COUNT=$((FAIL_COUNT + 1))
    printf '  [FAIL] %s\n' "$1"
}

check_local_template_and_tools() {
    echo "[0/4] Local template & CLI prerequisites"
    for cmd in openssl curl grep; do
        if command -v "$cmd" >/dev/null 2>&1; then
            log_pass "tool available: $cmd"
        else
            log_fail "missing required CLI tool: $cmd"
        fi
    done

    if [[ -f "$NGINX_CONF" ]]; then
        local required_patterns=(
            "__FEDLEARN_DOMAIN__"
            "Strict-Transport-Security"
            "Content-Security-Policy"
            "Referrer-Policy"
            "Permissions-Policy"
            "X-Content-Type-Options"
            "try_files \$uri \$uri/ /index.html;"
            "location /api/"
            "location /ws-logs"
            "location = /index.html"
            "location /assets/"
            "/.well-known/acme-challenge/"
        )
        local missing=0
        for pat in "${required_patterns[@]}"; do
            if ! grep -Fq "$pat" "$NGINX_CONF"; then
                log_fail "nginx template missing directive: $pat"
                missing=1
            fi
        done
        if [[ "$missing" -eq 0 ]]; then
            log_pass "nginx template validated ($NGINX_CONF)"
        fi
    else
        log_fail "nginx template not found: $NGINX_CONF"
    fi
}

run_dry_plan() {
    local preview_host="${HOST:-fedlearn.duckdns.org}"
    echo ""
    echo "=== FedLearn TLS Checklist (DRY-RUN) ==="
    echo "No live network connections executed (pass --host <domain> for live checks)."
    echo ""
    check_local_template_and_tools
    echo ""
    echo "[1/4] Let's Encrypt / Edge Certificate Inspection"
    echo "      Live command: openssl s_client -servername $preview_host -connect $preview_host:443 </dev/null 2>/dev/null | openssl x509 -noout -subject -issuer -dates -ext subjectAltName"
    echo "      Host command: sudo certbot certificates --domain $preview_host"
    echo ""
    echo "[2/4] HTTPS + HSTS + WSS Upgrade Verification"
    echo "      HTTP->HTTPS : curl -sSI -o /dev/null -w '%{http_code} %{redirect_url}\n' http://$preview_host/"
    echo "      HTTPS+HSTS  : curl -fsSI https://$preview_host/ | grep -i strict-transport-security"
    echo "      WSS upgrade : curl -i -N --http1.1 -H 'Connection: Upgrade' -H 'Upgrade: websocket' -H 'Sec-WebSocket-Version: 13' -H 'Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==' https://$preview_host/ws-logs"
    echo ""
    echo "[3/4] Certbot Auto-Renewal Dry Run & Timer"
    echo "      Host timer  : systemctl is-enabled certbot.timer && systemctl is-active certbot.timer"
    echo "      Renewal test: sudo certbot renew --dry-run"
    echo ""
    echo "[4/4] FL gRPC TLS Boundary Handshake (port $GRPC_PORT)"
    echo "      TLS probe   : openssl s_client -servername $preview_host -connect $preview_host:$GRPC_PORT </dev/null 2>/dev/null | openssl x509 -noout -subject -dates -ext subjectAltName"
    echo "      Cert perms  : stat -c '%a %U:%G %n' /etc/fedlearn/grpc/server.key /etc/fedlearn/grpc/server.crt"
    echo ""
    echo "Summary: pass=$PASS_COUNT warn=$WARN_COUNT fail=$FAIL_COUNT (dry-run)"
}

check_1_edge_cert() {
    echo ""
    echo "[1/4] Edge TLS Certificate Inspection ($HOST:443)"
    local cert_info=""
    if cert_info="$(openssl s_client -servername "$HOST" -connect "$HOST:443" </dev/null 2>/dev/null | openssl x509 -noout -subject -issuer -dates -ext subjectAltName 2>/dev/null)"; then
        printf '%s\n' "$cert_info" | sed 's/^/      /'
        if openssl s_client -servername "$HOST" -connect "$HOST:443" </dev/null 2>/dev/null | openssl x509 -noout -checkend 604800 >/dev/null 2>&1; then
            log_pass "edge certificate valid for >7 days"
        else
            log_warn "edge certificate expires within 7 days or failed expiry check"
        fi
    else
        log_fail "could not retrieve TLS certificate from $HOST:443"
    fi
}

check_2_https_hsts_wss() {
    echo ""
    echo "[2/4] HTTPS + HSTS + HTTP Redirect + WSS Upgrade ($HOST)"
    local http_status=""
    http_status="$(curl -sS -o /dev/null -w '%{http_code}' --max-time 10 "http://$HOST/" || true)"
    if [[ "$http_status" == "301" || "$http_status" == "308" ]]; then
        log_pass "HTTP :80 redirects cleanly (status=$http_status)"
    else
        log_warn "HTTP :80 returned status=${http_status:-unreachable} (expected 301)"
    fi

    local headers=""
    if headers="$(curl -fsSI --max-time 10 "https://$HOST/" 2>/dev/null)"; then
        if printf '%s\n' "$headers" | grep -qi '^strict-transport-security:.*max-age=31536000'; then
            log_pass "HTTPS :443 serves HSTS max-age=31536000"
        else
            log_fail "HTTPS :443 response missing Strict-Transport-Security max-age=31536000"
        fi
        for hdr in "content-security-policy" "referrer-policy" "permissions-policy" "x-content-type-options"; do
            if printf '%s\n' "$headers" | grep -qi "^${hdr}:"; then
                log_pass "HTTPS :443 serves security header: ${hdr}"
            else
                log_fail "HTTPS :443 response missing security header: ${hdr}"
            fi
        done
    else
        log_fail "HTTPS GET/HEAD failed on https://$HOST/"
    fi

    local ws_status=""
    ws_status="$(curl -sS -o /dev/null -w '%{http_code}' --http1.1 --max-time 10 \
        -H "Connection: Upgrade" \
        -H "Upgrade: websocket" \
        -H "Sec-WebSocket-Version: 13" \
        -H "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==" \
        "https://$HOST/ws-logs" || true)"
    if [[ "$ws_status" == "101" || "$ws_status" == "200" || "$ws_status" == "401" || "$ws_status" == "403" ]]; then
        # Raw /ws-logs without STOMP SockJS /auth cookie typically returns 101, 200 (SockJS), or 401/403 from Spring Security after proxy upgrade reachability.
        log_pass "WSS /ws-logs endpoint reachable through nginx upgrade proxy (status=$ws_status)"
    else
        log_fail "WSS /ws-logs probe failed (status=${ws_status:-unreachable})"
    fi
}

check_3_certbot_renewal() {
    echo ""
    echo "[3/4] Certbot Renewal Dry-Run & Systemd Timer"
    if [[ -n "$SSH_TARGET" ]]; then
        if ssh -o BatchMode=yes -o ConnectTimeout=10 "$SSH_TARGET" \
            "systemctl is-enabled certbot.timer >/dev/null 2>&1 && sudo -n certbot renew --dry-run >/dev/null 2>&1"; then
            log_pass "remote certbot.timer enabled and certbot renew --dry-run succeeded on $SSH_TARGET"
        else
            log_warn "remote certbot check failed or lacked passwordless sudo on $SSH_TARGET"
        fi
    elif [[ -d /etc/letsencrypt ]] && command -v certbot >/dev/null 2>&1; then
        if command -v systemctl >/dev/null 2>&1 && systemctl is-enabled certbot.timer >/dev/null 2>&1; then
            log_pass "local certbot.timer is enabled"
        else
            log_warn "certbot.timer status not verifiable locally"
        fi
        if [[ "$(id -u)" -eq 0 ]] && certbot renew --dry-run >/dev/null 2>&1; then
            log_pass "local certbot renew --dry-run succeeded"
        else
            log_warn "run 'sudo certbot renew --dry-run' on host to complete local renewal check"
        fi
    else
        log_warn "host-local certbot check skipped (pass --ssh user@host to check remote certbot.timer)"
    fi
}

check_4_grpc_tls() {
    echo ""
    echo "[4/4] FL gRPC TLS Boundary Handshake ($HOST:$GRPC_PORT)"
    local grpc_cert=""
    if grpc_cert="$(openssl s_client -servername "$HOST" -connect "$HOST:$GRPC_PORT" </dev/null 2>/dev/null | openssl x509 -noout -subject -dates -ext subjectAltName 2>/dev/null)"; then
        printf '%s\n' "$grpc_cert" | sed 's/^/      /'
        log_pass "gRPC TLS handshake succeeded on $HOST:$GRPC_PORT"
    else
        log_warn "no active gRPC TLS listener responded on $HOST:$GRPC_PORT (start an FL round first to probe an active port)"
    fi

    if [[ -n "$SSH_TARGET" ]]; then
        if ssh -o BatchMode=yes -o ConnectTimeout=10 "$SSH_TARGET" \
            "test -r /etc/fedlearn/grpc/server.crt && stat -c '%a %U:%G %n' /etc/fedlearn/grpc/server.key /etc/fedlearn/grpc/server.crt" 2>/dev/null; then
            log_pass "verified /etc/fedlearn/grpc/{server.key,server.crt} on $SSH_TARGET"
        else
            log_warn "could not inspect /etc/fedlearn/grpc/ on $SSH_TARGET"
        fi
    fi
}

main() {
    if [[ "$DRY_RUN" == true ]]; then
        run_dry_plan
    else
        echo "=== FedLearn TLS Checklist (LIVE: $HOST) ==="
        check_local_template_and_tools
        check_1_edge_cert
        check_2_https_hsts_wss
        check_3_certbot_renewal
        check_4_grpc_tls
        echo ""
        echo "Summary: pass=$PASS_COUNT warn=$WARN_COUNT fail=$FAIL_COUNT"
    fi

    if [[ "$FAIL_COUNT" -gt 0 ]]; then
        exit 1
    fi
}

main "$@"
