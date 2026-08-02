# Security Policy

## Supported versions

Security fixes are applied to the latest code on the default branch.

## Reporting a vulnerability

Please do not open a public issue for a suspected vulnerability. Use GitHub's
private vulnerability-reporting feature when it is enabled, or contact the
repository maintainer privately through the contact method on their GitHub
profile. Include reproduction steps, affected versions, impact, and any known
mitigation.

Do not include API keys, customer data, audit logs, or other sensitive data in
a report. You can normally expect an acknowledgement within seven days.

## Operational considerations

This reference project records queries, retrieved chunk identifiers, and model
responses in an audit log. Operators must assess whether those values contain
personal or confidential data, configure an appropriate retention policy, and
restrict file access before using the server with real data.
