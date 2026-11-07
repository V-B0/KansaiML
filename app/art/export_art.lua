-- Re-export the app's sprites after editing the sources in Aseprite (build_art.lua made them; edit freely):
--   aseprite -b --script-param root="$PWD" --script app/art/export_art.lua      (from the repository's root)
-- kansai-icons.aseprite and kansai-tiles.aseprite: one PNG per tagged frame, named by the tag (tiles get "tile-").
-- odysseus.aseprite and logo.aseprite: one PNG each. Hidden layers are left out, as Aseprite's own export does.

local root = app.params["root"]
assert(root, "run with --script-param root=/path/to/KansaiML")
local art = app.fs.joinPath(root, "app", "art")
local out = app.fs.joinPath(root, "app", "Resources", "sprites")
app.fs.makeAllDirectories(out)

local function frameImage(spr, frame)
  local img = Image(spr.width, spr.height, ColorMode.RGB)
  img:drawSprite(spr, frame)
  return img
end

local count = 0
for _, set in ipairs({ { "kansai-icons.aseprite", "" }, { "kansai-tiles.aseprite", "tile-" } }) do
  local spr = app.open(app.fs.joinPath(art, set[1]))
  for _, tag in ipairs(spr.tags) do
    frameImage(spr, tag.fromFrame.frameNumber):saveAs(app.fs.joinPath(out, set[2] .. tag.name .. ".png"))
    count = count + 1
  end
  spr:close()
end
for _, name in ipairs({ "odysseus", "logo" }) do
  local spr = app.open(app.fs.joinPath(art, name .. ".aseprite"))
  frameImage(spr, 1):saveAs(app.fs.joinPath(out, name .. ".png"))
  spr:close()
  count = count + 1
end
print("exported " .. count .. " sprites to " .. out)
