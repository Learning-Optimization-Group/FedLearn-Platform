declare const __dirname: string;
type FsLike = { readFileSync(path: string, encoding: 'utf8'): string };
type PathLike = { resolve(...segments: string[]): string };
// eslint-disable-next-line @typescript-eslint/no-require-imports
const fs: FsLike = require('fs');
// eslint-disable-next-line @typescript-eslint/no-require-imports
const path: PathLike = require('path');

function readPlistDictEntry(plistXml: string, key: string): string {
  const escaped = key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = plistXml.match(new RegExp(`<key>${escaped}</key>\\s*<dict>([\\s\\S]*?)</dict>`));
  if (!m || !m[1]) {
    throw new Error(`Missing <dict> entry for key "${key}"`);
  }
  return m[1];
}

function readPlistBool(plistXml: string, key: string): boolean {
  const escaped = key.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const m = plistXml.match(new RegExp(`<key>${escaped}</key>\\s*<(true|false)\\s*/>`));
  if (!m || !m[1]) {
    throw new Error(`Missing boolean entry for key "${key}"`);
  }
  return m[1] === 'true';
}

describe('iOS release vs debug App Transport Security (Info.plist / Info-Debug.plist)', () => {
  const releasePlist = fs.readFileSync(path.resolve(__dirname, '../../ios/FedLearn/Info.plist'), 'utf8');
  const debugPlist = fs.readFileSync(path.resolve(__dirname, '../../ios/FedLearn/Info-Debug.plist'), 'utf8');
  const pbxproj = fs.readFileSync(
    path.resolve(__dirname, '../../ios/FedLearn.xcodeproj/project.pbxproj'),
    'utf8',
  );

  test('release Info.plist enforces strict ATS with NSAllowsArbitraryLoads=false and NSAllowsLocalNetworking=false', () => {
    const ats = readPlistDictEntry(releasePlist, 'NSAppTransportSecurity');
    expect(readPlistBool(ats, 'NSAllowsArbitraryLoads')).toBe(false);
    expect(readPlistBool(ats, 'NSAllowsLocalNetworking')).toBe(false);
  });

  test('Info-Debug.plist permits local networking only in debug while keeping arbitrary loads disabled', () => {
    const ats = readPlistDictEntry(debugPlist, 'NSAppTransportSecurity');
    expect(readPlistBool(ats, 'NSAllowsArbitraryLoads')).toBe(false);
    expect(readPlistBool(ats, 'NSAllowsLocalNetworking')).toBe(true);
  });

  test('Xcode project wires Info-Debug.plist to Debug and Info.plist to Release', () => {
    expect(pbxproj).toContain('INFOPLIST_FILE = "FedLearn/Info-Debug.plist";');
    expect(pbxproj).toContain('INFOPLIST_FILE = FedLearn/Info.plist;');
  });

  test('both plists declare local network description, non-exempt encryption flag, and training BGTask identifier', () => {
    for (const plist of [releasePlist, debugPlist]) {
      expect(plist).toContain('<key>NSLocalNetworkUsageDescription</key>');
      expect(readPlistBool(plist, 'ITSAppUsesNonExemptEncryption')).toBe(false);
      expect(plist).toContain('<key>BGTaskSchedulerPermittedIdentifiers</key>');
      expect(plist).toContain('<string>$(PRODUCT_BUNDLE_IDENTIFIER).training</string>');
    }
  });
});
