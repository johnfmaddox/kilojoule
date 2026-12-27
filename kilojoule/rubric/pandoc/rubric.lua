--[[
rubric.lua -- pandoc Lua filter for exam rubric markdown files.

Document structure
------------------
## Problem 1: Title           level-1/2 heading  -> problem (own score box)
( 14 / 15 )                   optional score line under a problem heading,
                              before its parts: the problem's score (also
                              at the top of a file with no problem headings)
#### *Power Loop*              level-3+ heading   -> section banner
##### (a) ( / 15 ) Title      part heading (any level); score optional:
##### (a) ( 12 / 15 ) Title     ( / N ), ( ____ / N ), ( x / N Points )
- [ / 2] $h_1 = ...$          point-bearing item; score optional: [1.5 / 2]
##### (a) ( - / 15 ) Title     "-" for a score: none of its own, since the
- [- / 2] ...                   score of the part or problem above stands
                                for it (shown as a dash)
- $q_{out} = ...$             item without points (bullet only)

A file with no problem headings is treated as a single problem (no
per-problem boxes or summary table are drawn).

Score summation
---------------
Nothing is computed for a blank rubric. Once ANY score appears anywhere
in the file (it is being graded):
* part score    = written heading score, else the sum of its item scores
* problem score = written score line, else the sum of its part scores
* total         = sum of the problem scores
* every point-bearing item, part, or problem with no score is counted as
  0 AND a warning is issued naming it
* a written score that disagrees with the sum beneath it is kept, with a
  warning
* an item or part marked "-" counts for nothing itself: the written score
  of the part or problem above it stands for it (a warning if there is none)
Point values are always checked: a warning is issued when item points do
not add up to the part total (or parts to a problem's written total).

Warnings go through pandoc's logger ([WARNING] lines on stderr), so
`pandoc --fail-if-warnings` turns them into errors.

Replacements
------------
* `\\` typed at the end of a line            -> hard line break
* soft line breaks inside rubric items       -> hard line breaks
                                                (disable with metadata  rubric-keep-softbreaks: true)
* `1->2` style state transitions             -> $1\to2$
* $$\begin{align}...\end{align}$$            -> raw align environment
* metadata `replacements:` list of {from, to} literal text substitutions
* author `student_name` (placeholder)        -> blank name line

Metadata set for the template
-----------------------------
total-points    sum of all problem totals
total-awarded   sum of awarded problem scores (only once grading has begun)
problems        list of {short, awarded, possible} (only with 2+ problems)
]]

local stringify = pandoc.utils.stringify

local function raw(s) return pandoc.RawInline('latex', s) end

local function warn(msg)
  if pandoc.log and pandoc.log.warn then
    pandoc.log.warn('rubric: ' .. msg)
  else
    io.stderr:write('[WARNING] rubric: ' .. msg .. '\n')
  end
end

-- format a number without a trailing ".0"
local function num(x)
  if x == nil then return '' end
  if x == math.floor(x) then return string.format('%d', x) end
  return tostring(x)
end

local function differs(a, b) return math.abs(a - b) > 1e-9 end

local function trim_leading_space(inlines)
  while #inlines > 0 and (inlines[1].t == 'Space' or inlines[1].t == 'SoftBreak') do
    inlines:remove(1)
  end
  return inlines
end

-- short excerpt of an item's text for warning messages
local function excerpt(inlines)
  local s = stringify(inlines):gsub('%s+', ' ')
  if #s > 50 then s = s:sub(1, 47) .. '...' end
  return s
end

---------------------------------------------------------------------------
-- Inline replacements
---------------------------------------------------------------------------
local user_replacements = {}

local function apply_str_replacements(el)
  local text = el.text
  for _, r in ipairs(user_replacements) do
    text = text:gsub(r.from:gsub('%p', '%%%0'), (r.to:gsub('%%', '%%%%')))
  end
  -- 1->2  ==>  $1\to2$   (keeps any surrounding punctuation)
  local pre, a, b, post = text:match('^(.-)(%w+)%->(%w+)(.*)$')
  if a then
    local out = pandoc.Inlines{}
    if pre ~= '' then out:insert(pandoc.Str(pre)) end
    out:insert(pandoc.Math('InlineMath', a .. '\\to ' .. b))
    if post ~= '' then out:insert(pandoc.Str(post)) end
    return out
  end
  if text ~= el.text then return pandoc.Str(text) end
end

local function fix_display_math(el)
  -- a kiloJoule style's \color{#RRGGBB}, which the notebook reads as it is,
  -- as LaTeX spells it (kilojoule.styles.for_latex)
  local colored = el.text:gsub('\\color{#(%x%x%x%x%x%x)}', function(hex) return '\\color[HTML]{' .. hex:upper() .. '}' end)
  if colored ~= el.text then
    el.text = colored
    if not (el.mathtype == 'DisplayMath' and el.text:match('^%s*\\begin%{')) then return el end
  end
  -- $$\begin{align}..\end{align}$$ would become \[\begin{align}..\] (an error)
  if el.mathtype == 'DisplayMath' and el.text:match('^%s*\\begin%{') then
    return raw(el.text)
  end
end

local function fix_linebreaks(inlines)
  -- a literal "\\" typed at the end of a line is meant as a line break
  local out = pandoc.Inlines{}
  local i = 1
  while i <= #inlines do
    local el = inlines[i]
    if el.t == 'Str' and el.text == '\\\\' then
      out:insert(pandoc.LineBreak())
      local nxt = inlines[i + 1]
      if nxt and (nxt.t == 'SoftBreak' or nxt.t == 'Space') then i = i + 1 end
    else
      out:insert(el)
    end
    i = i + 1
  end
  return out
end

---------------------------------------------------------------------------
-- Parsing
---------------------------------------------------------------------------
-- "( 14 / 15 )", "( / 15 Points )", "( ____ / 15 )" -> awarded, possible
local SCORE_PAT = '^%s*%(%s*([%d%.]*)[_%s]*/%s*([%d%.]+)%s*%a*%s*%)%s*$'

-- Part heading:  (a) ( ______ / 15 Points ) Title
local function parse_part_heading(inlines)
  local text = stringify(inlines)
  local label, awarded, possible = text:match('^%s*%((%w+)%)%s*%(%s*([%d%.%-]*)[_%s]*/%s*([%d%.]+)')
  if not label then return nil end

  -- title = everything after the token that closes the score group
  local seen_slash, close_idx = false, nil
  for i, el in ipairs(inlines) do
    if el.t == 'Str' then
      if el.text:find('/', 1, true) then seen_slash = true end
      if seen_slash and el.text:find(')', 1, true) then close_idx = i; break end
    end
  end
  local title = pandoc.Inlines{}
  if close_idx then
    for i = close_idx + 1, #inlines do title:insert(inlines[i]) end
  end
  return {
    label = label,
    awarded = tonumber(awarded),
    covered = awarded == '-',
    possible = tonumber(possible),
    title = trim_leading_space(title),
    items = {},
  }
end

-- List item:  [ / 2] content     or   [1.5 / 2] content
local function parse_item_points(block)
  if not block or (block.t ~= 'Plain' and block.t ~= 'Para') then return nil end
  local inl = block.content
  if #inl == 0 or inl[1].t ~= 'Str' or inl[1].text:sub(1, 1) ~= '[' then return nil end

  -- gather leading text up to and including the first ']'
  local buf, last = '', nil
  for i, el in ipairs(inl) do
    if el.t == 'Str' then buf = buf .. el.text
    elseif el.t == 'Space' then buf = buf .. ' '
    else return nil end
    if el.t == 'Str' and el.text:find(']', 1, true) then last = i; break end
  end
  if not last then return nil end

  local awarded, possible, rest = buf:match('^%[%s*([%d%.%-]*)%s*/%s*([%d%.]+)%s*%](.*)$')
  if not possible then return nil end

  local content = pandoc.Inlines{}
  if rest ~= '' then content:insert(pandoc.Str(rest)) end
  for i = last + 1, #inl do content:insert(inl[i]) end
  return { awarded = tonumber(awarded), covered = awarded == '-', possible = tonumber(possible),
           content = trim_leading_space(content) }
end

local keep_softbreaks = false

-- Render a list; record point-bearing items on `part` (if any).
local function rubric_list(list, part, where)
  local blocks = pandoc.Blocks{ pandoc.RawBlock('latex', '\\begin{rubricitems}') }
  for _, item in ipairs(list.content) do
    local first = item[1]
    local pts = parse_item_points(first)
    local label, content
    if pts then
      if part then
        table.insert(part.items, { awarded = pts.awarded, covered = pts.covered, possible = pts.possible,
                                   text = excerpt(pts.content) })
      else
        warn(string.format('%s: scored item outside any part is not counted: "%s"', where, excerpt(pts.content)))
      end
      label = string.format('\\item[\\pts{%s}{%s}] ', pts.covered and '--' or num(pts.awarded), num(pts.possible))
      content = pts.content
    else
      label = '\\item[\\nopts] '
      content = (first and (first.t == 'Plain' or first.t == 'Para')) and first.content or pandoc.Inlines{}
    end
    if not keep_softbreaks then
      content = content:walk{ SoftBreak = function() return pandoc.LineBreak() end }
    end
    local head = pandoc.Inlines{ raw(label) }
    head:extend(content)
    blocks:insert(pandoc.Plain(head))
    for i = 2, #item do blocks:insert(item[i]) end
  end
  blocks:insert(pandoc.RawBlock('latex', '\\end{rubricitems}'))
  return blocks
end

local function new_problem(title, explicit)
  local short = stringify(title):match('^%s*(.-)%s*:') or stringify(title)
  return { title = title, short = short, explicit = explicit, parts = {} }
end

---------------------------------------------------------------------------
-- Scoring
---------------------------------------------------------------------------
local function any_scored(problems)
  for _, pr in ipairs(problems) do
    if pr.direct_awarded then return true end
    for _, p in ipairs(pr.parts) do
      if p.awarded or p.covered then return true end
      for _, it in ipairs(p.items) do
        if it.awarded or it.covered then return true end
      end
    end
  end
  return false
end

local function score_part(p, where, grading)
  local possible_sum, awarded_sum, any_item_scored = 0, 0, false
  local stands_for_items = p.awarded ~= nil or p.covered   -- a score on the part, or above it
  for _, it in ipairs(p.items) do
    possible_sum = possible_sum + it.possible
    if it.awarded then
      awarded_sum = awarded_sum + it.awarded
      any_item_scored = true
    elseif grading and not stands_for_items then
      if it.covered then
        warn(string.format('%s: item [- / %s] has no part score to stand for it, counted as 0: "%s"',
          where, num(it.possible), it.text))
      else
        warn(string.format('%s: item [ / %s] not scored, counted as 0: "%s"', where, num(it.possible), it.text))
      end
    end
  end
  if #p.items > 0 and differs(possible_sum, p.possible) then
    warn(string.format('%s: item points sum to %s but heading says %s', where, num(possible_sum), num(p.possible)))
  end
  if not grading or p.covered then return end   -- a covered part's score is the problem's
  if p.awarded then
    if any_item_scored and differs(p.awarded, awarded_sum) then
      warn(string.format('%s: heading score %s differs from item scores sum %s (keeping %s)',
        where, num(p.awarded), num(awarded_sum), num(p.awarded)))
    end
  elseif #p.items > 0 then
    p.awarded = awarded_sum
  else
    warn(string.format('%s: part not scored, counted as 0', where))
    p.awarded = 0
  end
end

local function score_problem(pr, grading)
  local name = pr.explicit and pr.short or 'rubric'
  if #pr.parts > 0 then
    local possible, awarded, covered = 0, 0, false
    for _, p in ipairs(pr.parts) do
      score_part(p, string.format('%s (%s)', name, p.label), grading)
      possible = possible + p.possible
      awarded = awarded + (p.awarded or 0)
      covered = covered or p.covered
    end
    if pr.direct_possible and differs(pr.direct_possible, possible) then
      warn(string.format('%s: score line says / %s but parts total %s (using %s)',
        name, num(pr.direct_possible), num(possible), num(possible)))
    end
    pr.possible = possible
    if grading then
      if covered and pr.direct_awarded == nil then
        warn(string.format('%s: parts marked - but no problem score to stand for them, counted as 0', name))
      elseif pr.direct_awarded and not covered and differs(pr.direct_awarded, awarded) then
        warn(string.format('%s: score line says %s but parts sum to %s (keeping %s)',
          name, num(pr.direct_awarded), num(awarded), num(pr.direct_awarded)))
      end
      pr.awarded = pr.direct_awarded or awarded
    end
  else
    pr.possible = pr.direct_possible
    if pr.possible == nil then
      if pr.explicit then
        warn(string.format('%s: no parts and no ( / N ) score line; problem has no point value', name))
      end
      return
    end
    if grading then
      if pr.direct_awarded == nil then
        warn(string.format('%s: problem not scored, counted as 0', name))
      end
      pr.awarded = pr.direct_awarded or 0
    end
  end
end

---------------------------------------------------------------------------
-- Main
---------------------------------------------------------------------------
function Pandoc(doc)
  local meta = doc.meta

  if meta['replacements'] then
    for _, r in ipairs(meta['replacements']) do
      table.insert(user_replacements, { from = stringify(r.from), to = stringify(r.to) })
    end
  end
  keep_softbreaks = meta['rubric-keep-softbreaks'] == true

  -- placeholder author -> blank
  if meta.author and stringify(meta.author):match('^%s*student_name%s*$') then
    meta.author = nil
  end

  -- inline-level replacements everywhere
  doc = doc:walk{
    Inlines = fix_linebreaks,
    Str = apply_str_replacements,
    Math = fix_display_math,
  }

  local out = pandoc.Blocks{}
  local problems = { new_problem(pandoc.Inlines{}, false) }   -- implicit problem for content before any problem heading
  local problem = problems[1]
  local part

  for _, blk in ipairs(doc.blocks) do
    local p = blk.t == 'Header' and parse_part_heading(blk.content)
    if p then
      part = p
      table.insert(problem.parts, p)
      out:insert(pandoc.Plain{})      -- placeholder, rendered after scoring
      p.out_index = #out
    elseif blk.t == 'Header' and blk.level <= 2 then
      part = nil
      problem = new_problem(blk.content, true)
      table.insert(problems, problem)
      out:insert(pandoc.Plain{})      -- placeholder, rendered after scoring
      problem.out_index = #out
    elseif blk.t == 'Header' then
      part = nil
      local inl = pandoc.Inlines{ raw('\\rubricsection{') }
      inl:extend(blk.content:walk{ Emph = function(e) return e.content end })
      inl:insert(raw('}'))
      out:insert(pandoc.Plain(inl))
    elseif (blk.t == 'Para' or blk.t == 'Plain') and #problem.parts == 0
        and problem.direct_possible == nil and stringify(blk):match(SCORE_PAT) then
      local a, b = stringify(blk):match(SCORE_PAT)
      problem.direct_awarded, problem.direct_possible = tonumber(a), tonumber(b)
    elseif blk.t == 'BulletList' or blk.t == 'OrderedList' then
      out:extend(rubric_list(blk, part, problem.explicit and problem.short or 'rubric'))
    else
      out:insert(blk)
    end
  end

  -- drop the implicit problem if it is empty
  if #problems > 1 and #problems[1].parts == 0 then table.remove(problems, 1) end

  local grading = any_scored(problems)
  for _, pr in ipairs(problems) do score_problem(pr, grading) end

  -- render problem and part headings
  for _, pr in ipairs(problems) do
    if pr.out_index then
      local inl = pandoc.Inlines{ raw('\\rubricproblem{') }
      inl:extend(pr.title)
      inl:insert(raw(string.format('}{%s}{%s}', num(pr.awarded), num(pr.possible))))
      out[pr.out_index] = pandoc.Plain(inl)
    end
    for _, p in ipairs(pr.parts) do
      local inl = pandoc.Inlines{
        raw(string.format('\\rubricpart{%s}{%s}{%s}{', p.label, p.covered and '--' or num(p.awarded),
          num(p.possible))) }
      inl:extend(p.title)
      inl:insert(raw('}'))
      out[p.out_index] = pandoc.Plain(inl)
    end
  end

  -- totals for the title block
  local total, awarded_total, n_valued = 0, 0, 0
  local summary = pandoc.List{}
  for _, pr in ipairs(problems) do
    if pr.possible then
      n_valued = n_valued + 1
      -- "Problem 1 (2 of 3)" is one of the problems number 1 is drawn from (D134): a copy has one of them
      local k = pr.short:match('%((%d+) of %d+%)$')
      if k == nil or k == '1' then
        total = total + pr.possible
        awarded_total = awarded_total + (pr.awarded or 0)
      end
      summary:insert(pandoc.MetaMap{
        short = pandoc.MetaInlines{ pandoc.Str(pr.short) },
        awarded = pandoc.MetaString(num(pr.awarded)),
        possible = pandoc.MetaString(num(pr.possible)),
      })
    end
  end
  if n_valued > 0 then
    meta['total-points'] = num(total)
    if grading then meta['total-awarded'] = num(awarded_total) end
  end
  if #summary >= 2 then meta['problems'] = summary end

  return pandoc.Pandoc(out, meta)
end

return { { Pandoc = Pandoc } }
