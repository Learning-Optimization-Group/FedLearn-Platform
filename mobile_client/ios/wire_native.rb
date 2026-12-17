#!/usr/bin/env ruby
# wire_native.rb — adds the FedLearn app-target glue that lives OUTSIDE CocoaPods to
# FedLearn.xcodeproj (the C++ core + bridge are handled by FedLearnCore.podspec; these are the
# app-target Swift/bridging bits the pod can't add):
#   1. FedLearn/DeviceState.swift  -> the app target's compile sources
#   2. SWIFT_OBJC_BRIDGING_HEADER  -> FedLearn/FedLearn-Bridging-Header.h
#   3. HEADER_SEARCH_PATHS         -> ../bridge/common, ../shared/include (so the bridging header
#                                     resolves DeviceState.h even before the native pod is installed)
#
# Idempotent — generate_xcodeproj.sh calls this after creating the project; safe to re-run.
# Requires the `xcodeproj` gem (`gem install xcodeproj`), the same library CocoaPods uses.
require 'xcodeproj'

ios_dir   = File.dirname(File.expand_path(__FILE__))
proj_path = File.join(ios_dir, 'FedLearn.xcodeproj')
abort("✗ #{proj_path} not found — run ./generate_xcodeproj.sh first") unless File.exist?(proj_path)

proj   = Xcodeproj::Project.open(proj_path)
target = proj.targets.find { |t| t.name == 'FedLearn' } or abort('✗ FedLearn target not found')
group  = proj.main_group.find_subpath('FedLearn', true)

# 1. App-target Swift/ObjC sources (idempotent)
app_sources = [
  'FedLearn/DeviceState.swift',
  'FedLearn/ArtifactService.swift',
  'FedLearn/ArtifactService.m',
]
app_sources.each do |rel_path|
  base = File.basename(rel_path)
  existing = group.files.find { |f| f.path == rel_path || f.path == base }
  if existing && existing.path != rel_path
    existing.path = rel_path
    existing.name = base
    puts "~ fixed #{base} path -> #{rel_path}"
  end
  ref = existing || group.new_reference(rel_path)
  ref.name = base
  in_target = target.source_build_phase.files_references.any? { |r| r == ref || r.path == rel_path || r.path == base }
  if in_target
    puts "= #{base} already in target"
  else
    target.add_file_references([ref])
    puts "+ added #{rel_path} to the FedLearn target"
  end
end

# 2. Attach FedLearn.xcconfig at project level if present
xcconfig_path = File.join(ios_dir, 'FedLearn.xcconfig')
if File.exist?(xcconfig_path)
  xcconfig_ref = proj.main_group.files.find { |f| f.path == 'FedLearn.xcconfig' } ||
                 proj.main_group.new_reference('FedLearn.xcconfig')
  proj.build_configurations.each do |c|
    c.base_configuration_reference = xcconfig_ref
  end
  puts '+ attached FedLearn.xcconfig to project configurations'
end

# 3. Bridging header, header search paths, ATS split (Debug vs Release), and signing defaults
info_debug = File.join(ios_dir, 'FedLearn', 'Info-Debug.plist')
if File.exist?(info_debug) && !group.files.any? { |f| f.path == 'FedLearn/Info-Debug.plist' || f.path == 'Info-Debug.plist' }
  dbg_ref = group.new_reference('FedLearn/Info-Debug.plist')
  dbg_ref.name = 'Info-Debug.plist'
end

extra_paths = ['$(SRCROOT)/../bridge/common', '$(SRCROOT)/../shared/include']
target.build_configurations.each do |c|
  if c.name == 'Debug' && File.exist?(info_debug)
    c.build_settings['INFOPLIST_FILE'] = 'FedLearn/Info-Debug.plist'
  else
    c.build_settings['INFOPLIST_FILE'] = 'FedLearn/Info.plist'
  end
  c.build_settings['SWIFT_OBJC_BRIDGING_HEADER'] = 'FedLearn/FedLearn-Bridging-Header.h'
  c.build_settings['CODE_SIGN_STYLE'] = 'Automatic'
  # Leave DEVELOPMENT_TEAM unset on target buildSettings so FedLearn.xcconfig / LocalSigning.xcconfig
  # on the project configuration controls signing unless overridden on the command line or Xcode UI.
  if c.build_settings['DEVELOPMENT_TEAM'] == '$(FEDLEARN_DEVELOPMENT_TEAM)'
    c.build_settings.delete('DEVELOPMENT_TEAM')
  end
  c.build_settings['IPHONEOS_DEPLOYMENT_TARGET'] = '15.1'
  c.build_settings['MARKETING_VERSION'] = '2.1.0'
  hsp = c.build_settings['HEADER_SEARCH_PATHS'] || ['$(inherited)']
  hsp = [hsp] unless hsp.is_a?(Array)
  extra_paths.each { |p| hsp << p unless hsp.include?(p) }
  c.build_settings['HEADER_SEARCH_PATHS'] = hsp
end

proj.build_configurations.each do |c|
  c.build_settings['CODE_SIGN_IDENTITY[sdk=iphoneos*]'] = 'Apple Development'
  c.build_settings['EXCLUDED_ARCHS[sdk=iphonesimulator*]'] = 'x86_64'
end
puts '+ set SWIFT_OBJC_BRIDGING_HEADER + HEADER_SEARCH_PATHS + Apple Developer signing defaults'

proj.save
puts "✓ wired app-target glue into #{File.basename(proj_path)}"
