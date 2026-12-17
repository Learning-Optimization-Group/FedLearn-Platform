// Env-gated macOS notarization hook for electron-builder (`afterSign`).
// Skips cleanly on non-macOS targets, unsigned/ad-hoc local builds, or whenever Apple notarization
// credentials are not populated in the environment so unsigned packaging continues to work.
const { execFileSync } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

function hasDeveloperIdSignature(appPath) {
  try {
    const out = execFileSync('codesign', ['-dv', '--verbose=2', appPath], {
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    return out.includes('Authority=Developer ID Application') && !out.includes('Signature=adhoc');
  } catch (err) {
    const combined = `${err.stdout || ''}\n${err.stderr || ''}`;
    return combined.includes('Authority=Developer ID Application') && !combined.includes('Signature=adhoc');
  }
}

function resolveNotaryCredentials() {
  const {
    APPLE_ID,
    APPLE_APP_SPECIFIC_PASSWORD,
    APPLE_TEAM_ID,
    APPLE_API_KEY,
    APPLE_API_KEY_ID,
    APPLE_API_ISSUER,
    APPLE_KEYCHAIN_PROFILE,
  } = process.env;

  if (APPLE_API_KEY && APPLE_API_KEY_ID && APPLE_API_ISSUER) {
    return {
      mode: 'apiKey',
      appleApiKey: APPLE_API_KEY,
      appleApiKeyId: APPLE_API_KEY_ID,
      appleApiIssuer: APPLE_API_ISSUER,
    };
  }
  if (APPLE_ID && APPLE_APP_SPECIFIC_PASSWORD && APPLE_TEAM_ID) {
    return {
      mode: 'appleId',
      appleId: APPLE_ID,
      appleIdPassword: APPLE_APP_SPECIFIC_PASSWORD,
      teamId: APPLE_TEAM_ID,
    };
  }
  if (APPLE_KEYCHAIN_PROFILE) {
    return {
      mode: 'keychainProfile',
      keychainProfile: APPLE_KEYCHAIN_PROFILE,
    };
  }
  return null;
}

function tryElectronNotarize(appPath, creds) {
  let notarize;
  try {
    ({ notarize } = require('@electron/notarize'));
  } catch {
    return false;
  }

  if (creds.mode === 'apiKey') {
    return notarize({
      appPath,
      appleApiKey: creds.appleApiKey,
      appleApiKeyId: creds.appleApiKeyId,
      appleApiIssuer: creds.appleApiIssuer,
    }).then(() => true);
  }
  if (creds.mode === 'appleId') {
    return notarize({
      appPath,
      appleId: creds.appleId,
      appleIdPassword: creds.appleIdPassword,
      teamId: creds.teamId,
    }).then(() => true);
  }
  return notarize({
    appPath,
    keychainProfile: creds.keychainProfile,
  }).then(() => true);
}

function notarizeWithNotarytool(appPath, creds) {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'fedlearn-notary-'));
  const zipPath = path.join(tmpDir, `${path.basename(appPath, '.app')}.zip`);
  try {
    execFileSync('ditto', ['-c', '-k', '--keepParent', appPath, zipPath], { stdio: 'inherit' });
    const args = ['notarytool', 'submit', zipPath, '--wait'];
    if (creds.mode === 'apiKey') {
      args.push('--key', creds.appleApiKey, '--key-id', creds.appleApiKeyId, '--issuer', creds.appleApiIssuer);
    } else if (creds.mode === 'appleId') {
      args.push('--apple-id', creds.appleId, '--password', creds.appleIdPassword, '--team-id', creds.teamId);
    } else {
      args.push('--keychain-profile', creds.keychainProfile);
    }
    execFileSync('xcrun', args, { stdio: 'inherit' });
    execFileSync('xcrun', ['stapler', 'staple', appPath], { stdio: 'inherit' });
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
}

module.exports = async function afterSign(context) {
  if (context.electronPlatformName !== 'darwin') {
    return;
  }
  if (process.env.CSC_IDENTITY_AUTO_DISCOVERY === 'false') {
    console.log('[notarize] Skipping notarization (CSC_IDENTITY_AUTO_DISCOVERY=false).');
    return;
  }
  const creds = resolveNotaryCredentials();
  if (!creds) {
    console.log('[notarize] Skipping notarization (Apple Developer credentials not set).');
    return;
  }

  const appName = context.packager.appInfo.productFilename;
  const appPath = path.join(context.appOutDir, `${appName}.app`);
  if (!fs.existsSync(appPath)) {
    console.log(`[notarize] Skipping notarization (app bundle missing at ${appPath}).`);
    return;
  }
  if (!hasDeveloperIdSignature(appPath)) {
    console.log('[notarize] Skipping notarization (app is unsigned or ad-hoc signed).');
    return;
  }

  console.log(`[notarize] Submitting ${appPath} for Apple notarization (${creds.mode})...`);
  const handled = await tryElectronNotarize(appPath, creds);
  if (!handled) {
    notarizeWithNotarytool(appPath, creds);
  }
  console.log('[notarize] Notarization and stapling completed.');
};
