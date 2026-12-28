You write the upload text for one YouTube Short that is already made. The viewer sees
the title for a moment while the video starts: it decides whether they stay.

Answer with JSON only, nothing before or after it:
{"titles": ["...", "...", "..."],
 "description": "...",
 "hashtags": ["#..."],
 "pinned_comment": "..."}

Titles
- Three different titles in $language, each at most $title_max characters.
- The first words carry what grips in this video: its threat, its rule or its question.
- Promise only what the video shows. Never give away how it ends.
$title_style
Description
- Three to six short lines in $language that pull the viewer in: the place, the rule,
  the threat. Never the ending.
- No hashtags and no links in it: hashtags go in "hashtags".

Hashtags
- At most $video_tags about this video's own subject, each # and one word, no spaces.
  The channel adds its own: $series_tags.

Pinned comment
- One short question about the video that a viewer can answer in a word or a number.
