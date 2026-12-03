# Validate the publisher from the exact target commit without executing its code.
require "yaml"

workflow = YAML.safe_load(STDIN.read)
# Psych resolves the unquoted GitHub Actions key "on" to true under YAML 1.1.
events = workflow.fetch("on") { workflow.fetch(true) }
abort "Publisher must use workflow_dispatch exclusively" unless events.keys == ["workflow_dispatch"]
inputs = events.fetch("workflow_dispatch").fetch("inputs")
provided = %w[release_tag solver_release]
provided.each do |key|
  definition = inputs[key]
  abort "Publisher must require the string input #{key}" unless
    definition.is_a?(Hash) && definition["type"] == "string" && definition["required"] == true
end
inputs.each do |key, definition|
  next if provided.include?(key)
  abort "Caller cannot supply required publisher input #{key}" if
    definition["required"] && !definition.key?("default")
end
