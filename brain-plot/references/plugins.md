# Plugins

For v5.0 extension metadata see `brainplot.plugins.list_plugin_tier_modules`. Registry keys can share
a Python namespace. Use the installed figure catalogue for ordinary plotting.

```python
from brainplot import plugins

available = plugins.list_plugins()
plugin = plugins.get_plugin("templates_gfp")
```

For custom renderers see `help(plugins.PlotPlugin)` and `help(plugins.register_plugin)`. Check the payload
with `plugins.validate_plugin_payload`. Inspect `plugins.get_plugin_load_diagnostics()` for discovery failures.
Only load trusted third-party code.
