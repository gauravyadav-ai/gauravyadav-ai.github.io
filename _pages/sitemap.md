---
layout: archive
title: "Sitemap"
permalink: /sitemap/
author_profile: true
---

<h2>Pages</h2>
<ul>
  <li><a href="{{ '/' | relative_url }}">Home</a></li>
  {% for item in site.data.navigation.main %}
  <li><a href="{{ item.url | relative_url }}">{{ item.title | escape }}</a></li>
  {% endfor %}
  <li><a href="{{ site.tag_archive.path | relative_url }}">Browse posts by tag</a></li>
</ul>

<h2>Posts</h2>
<ul>
  {% for post in site.posts %}
  <li>
    <a href="{{ post.url | relative_url }}">{{ post.title | escape }}</a>
    <small> &middot; <time datetime="{{ post.date | date_to_xmlschema }}">{{ post.date | date: "%-d %B %Y" }}</time></small>
  </li>
  {% endfor %}
</ul>

[XML sitemap]({{ '/sitemap.xml' | relative_url }})
